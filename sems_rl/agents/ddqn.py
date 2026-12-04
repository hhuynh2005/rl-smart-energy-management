"""Double DQN với kiến trúc Dueling bằng PyTorch — phần việc của Lý Đình Sơn.

Thứ tự trong file bám theo mã giả: ReplayBuffer (D) -> DuelingQNetwork (Q, Q̂) -> DDQNAgent
(khởi tạo -> Sampling -> Training).
Khớp mã giả Deep Q-learning with Experience Replay (Mnih và cộng sự, 2015):
replay memory D, mạng Q(·;θ), mạng đích Q̂(·;θ⁻) gán lại Q̂ = Q mỗi C bước,
loss bình phương (y_j - Q(φ_j, a_j; θ))². Double (van Hasselt 2015) và Dueling
(Wang 2015) là tuỳ chọn mở rộng qua cờ ``double`` / ``dueling``.

Mã giả và vị trí cài đặt (các comment "[Dòng N]" trong file trỏ về bảng này):
 1  Initialize replay memory D to capacity N               -> ReplayBuffer, DDQNAgent.__init__
 2  Initialize action-value function Q with random θ       -> DDQNAgent.__init__ (self.online)
 3  Initialize target Q̂ with weights θ⁻ = θ               -> DDQNAgent.__init__ (self.target)
 4  For episode = 1, M do                                  -> train_ddqn.py (vòng lặp + env.reset)
 5    Initialize s₁ = {x₁}, φ₁ = φ(s₁)                     -> train_ddqn.py (env.reset; φ = quan sát 7 chiều)
 6    For t = 1, T do                                      -> train_ddqn.py (vòng lặp bước)
      [Sampling]
 7      With probability ε select a random action aₜ       -> select_action_index (nhánh ngẫu nhiên)
 8      otherwise aₜ = argmax_a Q(φ(sₜ), a; θ)             -> select_action_index -> _greedy
 9      Execute aₜ, observe rₜ and xₜ₊₁                    -> train_ddqn.py (env.step(action_value(k)))
10      Set sₜ₊₁, preprocess φₜ₊₁ = φ(sₜ₊₁)               -> train_ddqn.py (next_observation)
11      Store transition (φₜ, aₜ, rₜ, φₜ₊₁) in D           -> ReplayBuffer.add
      [Training]
12      Sample random minibatch from D                     -> ReplayBuffer.sample, gọi trong update
13      Set yⱼ = rⱼ if episode terminates at j+1           -> compute_target
14          yⱼ = rⱼ + γ max_a' Q̂(φⱼ₊₁, a'; θ⁻) otherwise   -> compute_target
15      Gradient descent step on (yⱼ - Q(φⱼ, aⱼ; θ))²      -> update
16      Every C steps reset Q̂ = Q                          -> update -> hard_update
17    End For / 18 End For                                 -> train_ddqn.py
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class DDQNConfig:
    """Siêu tham số khởi đầu theo báo cáo TH2 (bảng của Thuật toán 4)."""

    observation_dim: int = 7
    num_actions: int = 11
    hidden_size: int = 256
    learning_rate: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.005  # chỉ dùng cho soft_update() thủ công; update() dùng Q̂ = Q mỗi C bước
    target_update_interval: int = 1_000  # [Dòng 16] C: chu kỳ reset Q̂ = Q
    batch_size: int = 256
    buffer_size: int = 200_000  # [Dòng 1] N: dung lượng replay memory D
    learning_starts: int = 5_000
    epsilon_start: float = 1.0  # [Dòng 7] ε ban đầu
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    grad_clip_norm: float = 10.0
    double: bool = False  # [Dòng 14] False: y = r + γ max_a' Q̂(φ', a'; θ⁻) đúng như mã giả
    dueling: bool = True

    def __post_init__(self):
        if self.num_actions < 2:
            raise ValueError("Cần ít nhất 2 mức hành động rời rạc.")
        if min(self.observation_dim, self.hidden_size) < 1:
            raise ValueError("Số chiều và kích thước mạng phải dương.")
        if not 0 < self.learning_rate or not 0 < self.grad_clip_norm:
            raise ValueError("Learning rate và ngưỡng cắt gradient phải dương.")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("Cần gamma trong [0, 1] và tau trong (0, 1].")
        if not 1 <= self.batch_size <= self.buffer_size or self.learning_starts < 0:
            raise ValueError("Cần 1 <= batch_size <= buffer_size và learning_starts >= 0.")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Cần 0 <= epsilon_end <= epsilon_start <= 1.")
        if self.epsilon_decay_steps < 1:
            raise ValueError("Số bước giảm epsilon phải dương.")
        if self.target_update_interval < 1:
            raise ValueError("Chu kỳ C cập nhật mạng đích phải dương.")


class LossMetrics(dict):
    def __float__(self):
        return float(self.get("loss", 0.0))

    def __array__(self):
        return np.array(float(self))


def build_action_grid(num_actions):
    """a = -1 + 2k/(K-1): cùng công thức với DiscretizeActionWrapper; k ở giữa là pin nghỉ."""
    return np.linspace(-1.0, 1.0, int(num_actions), dtype=np.float32)


# [Dòng 1] Replay memory D
class ReplayBuffer:
    """[Dòng 1] Replay memory D dung lượng N; lưu (φ_t, a_t, r_t, φ_{t+1}) với a_t là chỉ số k."""

    def __init__(self, config, seed=0):
        self.capacity = config.buffer_size
        self.observations = np.empty((self.capacity, config.observation_dim), np.float32)
        self.actions = np.empty((self.capacity, 1), np.int64)
        self.rewards = np.empty((self.capacity, 1), np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.terminated = np.empty((self.capacity, 1), np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, observation, action_index, reward, next_observation, terminated):
        """[Dòng 11] Store transition (φ_t, a_t, r_t, φ_{t+1}) in D."""
        i = self.position
        self.observations[i] = observation
        self.actions[i] = int(action_index)
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        # Chỉ terminated tắt bootstrap; truncated (hết ngày) không được lưu ở đây.
        self.terminated[i] = terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push(self, observation, action_index, reward, next_observation, terminated):
        self.add(observation, action_index, reward, next_observation, terminated)

    def sample(self, batch_size, device):
        """[Dòng 12] Sample random minibatch of transitions (φ_j, a_j, r_j, φ_{j+1}) from D."""
        if self.size < batch_size:
            raise ValueError("Replay buffer chưa đủ trải nghiệm để lấy một batch.")
        indices = self.rng.integers(self.size, size=batch_size)
        arrays = (
            self.observations, self.actions, self.rewards,
            self.next_observations, self.terminated,
        )
        return tuple(torch.as_tensor(x[indices], device=device) for x in arrays)


# [Dòng 2-3] Hàm giá trị hành động Q(·; θ): dùng cho cả mạng chính Q và mạng đích Q̂
class DuelingQNetwork(nn.Module):
    """Thân chung 2 lớp ẩn -> V(s) và A(s,k); Q = V + A - mean_k A.

    Khi dueling=False, output_head cho thẳng Q (DQN thường) để chạy ablation.
    """

    def __init__(self, config=None, state_dim=None, num_actions=None, hidden_size=256, dueling=True):
        super().__init__()
        if not isinstance(config, DDQNConfig):
            cfg_obs_dim = state_dim if state_dim is not None else (config if isinstance(config, int) else 7)
            cfg_num_actions = num_actions if num_actions is not None else 11
            config = DDQNConfig(
                observation_dim=cfg_obs_dim,
                num_actions=cfg_num_actions,
                hidden_size=hidden_size,
                dueling=dueling,
            )
        self.config = config
        self.dueling = config.dueling
        self.trunk = nn.Sequential(
            nn.Linear(config.observation_dim, config.hidden_size), nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size), nn.ReLU(),
        )
        self.value_head = nn.Linear(config.hidden_size, 1) if config.dueling else None
        self.output_head = nn.Linear(config.hidden_size, config.num_actions)

    def heads(self, observations):
        """Trả (V, A) chưa ghép; chỉ có nghĩa với kiến trúc Dueling."""
        if not self.dueling:
            raise ValueError("Mạng không dùng Dueling nên không tách được V và A.")
        features = self.trunk(observations)
        return self.value_head(features), self.output_head(features)

    def forward(self, observations):
        if not self.dueling:
            return self.output_head(self.trunk(observations))
        value, advantage = self.heads(observations)
        # Trừ trung bình A để V và A xác định duy nhất (Wang và cộng sự, công thức 9).
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class DDQNAgent:
    """Bộ điều khiển DDQN; predict trả hành động LIÊN TỤC giống SAC để dùng chung đánh giá."""

    # ========================================================================
    # [Dòng 1-3] Khởi tạo D, Q(θ), Q̂(θ⁻ = θ)
    # ========================================================================

    def __init__(self, config=None, seed=0, device="cpu", **kwargs):
        if not isinstance(config, DDQNConfig):
            cfg_dict = {}
            if isinstance(config, dict):
                cfg_dict.update(config)
            if "state_dim" in kwargs:
                cfg_dict["observation_dim"] = kwargs.pop("state_dim")
            if "num_actions" in kwargs:
                cfg_dict["num_actions"] = kwargs.pop("num_actions")
            if "batch_size" in kwargs:
                cfg_dict["batch_size"] = kwargs.pop("batch_size")
            if "n_start" in kwargs:
                cfg_dict["learning_starts"] = kwargs.pop("n_start")
            if "eps_start" in kwargs:
                cfg_dict["epsilon_start"] = kwargs.pop("eps_start")
            if "eps_end" in kwargs:
                cfg_dict["epsilon_end"] = kwargs.pop("eps_end")
            if "n_decay" in kwargs:
                cfg_dict["epsilon_decay_steps"] = kwargs.pop("n_decay")
            if "tau" in kwargs:
                cfg_dict["tau"] = kwargs.pop("tau")
            cfg_dict.update(kwargs)
            self.config = DDQNConfig(**cfg_dict)
        else:
            self.config = config
        self.device = torch.device(device)
        self.seed = seed
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        # [Dòng 1] Initialize replay memory D to capacity N
        self.buffer = ReplayBuffer(self.config, seed)
        self.replay_buffer = self.buffer
        # [Dòng 2] Initialize action-value function Q with random weights θ
        self.online = DuelingQNetwork(self.config).to(self.device)
        # [Dòng 3] Initialize target action-value function Q̂ with weights θ⁻ = θ
        self.target = deepcopy(self.online).requires_grad_(False)
        self.q_net = self.online
        self.target_net = self.target
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=self.config.learning_rate
        )
        self.action_grid = build_action_grid(self.config.num_actions)
        self.rng = np.random.default_rng(seed)
        self.update_count = 0

    # ========================================================================
    # [Sampling - Dòng 7-9] Chọn a_t và đổi ra lệnh để execute (vòng lặp ở train_ddqn.py)
    # ========================================================================

    def epsilon(self, step):
        """[Dòng 7] ε dùng ở bước Sampling: giảm tuyến tính theo bước môi trường TOÀN CỤC, rồi giữ epsilon_end."""
        c = self.config
        fraction = step / c.epsilon_decay_steps
        if fraction >= 1.0:
            return c.epsilon_end  # giữ đúng giá trị, tránh sai số 1 - 0.95
        return max(c.epsilon_end, c.epsilon_start - (c.epsilon_start - c.epsilon_end) * fraction)

    def compute_epsilon(self, step):
        return self.epsilon(step)

    def select_action_index(self, observation, epsilon=0.0):
        """ε-greedy trên một quan sát; argmax lấy chỉ số nhỏ nhất khi hòa."""
        # [Dòng 7] With probability ε select a random action a_t
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.config.num_actions))
        # [Dòng 8] otherwise select a_t = argmax_a Q(φ(s_t), a; θ)
        indices, _ = self._greedy(observation)
        return int(indices[0])

    def _greedy(self, observation):
        """[Dòng 8] argmax_a Q(φ, a; θ) trên mạng chính."""
        observations, single = self._observations(observation)
        with torch.no_grad():
            indices = self.online(observations).argmax(dim=-1).cpu().numpy()
        return indices, single

    def _observations(self, observation):
        values = np.asarray(observation, dtype=np.float32)
        if values.ndim not in (1, 2) or values.shape[-1] != self.config.observation_dim:
            raise ValueError("Quan sát phải có dạng (observation_dim,) hoặc (batch, observation_dim).")
        if not np.isfinite(values).all():
            raise ValueError("Quan sát chứa NaN hoặc vô cực.")
        single = values.ndim == 1
        tensor = torch.as_tensor(values, device=self.device)
        return (tensor.unsqueeze(0) if single else tensor), single

    def select_action(self, observation, step=0, eval_mode=True):
        eps = 0.0 if eval_mode else self.epsilon(step)
        return self.select_action_index(observation, eps)

    def action_value(self, k):
        """[Dòng 9] Đổi chỉ số a_t = k thành lệnh liên tục để execute trong môi trường."""
        return float(self.action_grid[int(k)])

    # ========================================================================
    # [Training - Dòng 12-16] Cập nhật Q(θ) và reset Q̂ = Q mỗi C bước
    # ========================================================================

    def update(self):
        """[Dòng 12-16] Khối [Training] của mã giả: một bước gradient rồi Q̂ = Q mỗi C bước."""
        # [Dòng 12] Sample random minibatch of transitions (φ_j, a_j, r_j, φ_{j+1}) from D
        observations, actions, rewards, next_observations, terminated = self.buffer.sample(
            self.config.batch_size, self.device
        )
        # [Dòng 13-14] Set y_j
        targets = self.compute_target(rewards, next_observations, terminated)
        # [Dòng 15] Perform a gradient descent step on (y_j - Q(φ_j, a_j; θ))² w.r.t. θ
        q = self.online(observations).gather(1, actions.long())
        loss = F.mse_loss(q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.online.parameters(), max_norm=self.config.grad_clip_norm
        )
        self.optimizer.step()

        # [Dòng 16] Every C steps reset Q̂ = Q
        self.update_count += 1
        if self.update_count % self.config.target_update_interval == 0:
            self.hard_update()

        metrics = {
            "loss": loss.item(), "q_mean": q.mean().item(),
            "td_error_mean": (q - targets).abs().mean().item(),
        }
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"DDQN gặp giá trị không hữu hạn: {metrics}")
        return LossMetrics(metrics)

    def compute_target(self, rewards, next_observations, terminated):
        """[Dòng 13-14] Set y_j = r_j                                  nếu episode kết thúc ở bước j+1
                            r_j + γ max_{a'} Q̂(φ_{j+1}, a'; θ⁻)   ngược lại.

        Khi double=True (mở rộng): thay max bằng Q̂(φ_{j+1}, argmax_a Q(φ_{j+1}, a; θ); θ⁻).
        """
        with torch.no_grad():
            next_target_q = self.target(next_observations)
            if self.config.double:
                best = self.online(next_observations).argmax(dim=-1, keepdim=True)
                next_q = next_target_q.gather(1, best)
            else:
                # [Dòng 14] max_{a'} Q̂(φ_{j+1}, a'; θ⁻)
                next_q = next_target_q.max(dim=-1, keepdim=True).values
            # [Dòng 13] (1 - terminated) = 0 khi kết thúc -> y_j = r_j
            return rewards + self.config.gamma * (1.0 - terminated) * next_q

    def hard_update(self):
        """[Dòng 16] Reset Q̂ = Q: chép toàn bộ θ sang θ⁻."""
        self.target.load_state_dict(self.online.state_dict())

    def soft_update(self, tau=None):
        tau = self.config.tau if tau is None else tau
        with torch.no_grad():
            for target_param, online_param in zip(self.target.parameters(), self.online.parameters()):
                target_param.data.copy_(tau * online_param.data + (1.0 - tau) * target_param.data)

    # ========================================================================
    # Ngoài mã giả: suy luận, giải thích, lưu/nạp mô hình
    # ========================================================================

    def q_values(self, observation):
        observations, _ = self._observations(observation)
        with torch.no_grad():
            return self.online(observations)[0].cpu().numpy()

    def explain(self, observation):
        """Q(s,k) cho mọi k, cùng V(s) và A(s,k) nếu là Dueling — dùng cho 3D và dashboard."""
        observations, _ = self._observations(observation)
        with torch.no_grad():
            q = self.online(observations)[0].cpu().numpy()
            value = advantages = None
            if self.config.dueling:
                v, a = self.online.heads(observations)
                value = float(v[0, 0])
                advantages = a[0].cpu().numpy().astype(float).tolist()
        return {
            "q_values": q.astype(float).tolist(), "v_value": value,
            "advantages": advantages, "chosen_k": int(np.argmax(q)),
        }

    def predict(self, observation, deterministic=True):
        """Trả (action, None) như SB3; một quan sát -> shape (1,), float32, thuộc action_grid."""
        if deterministic:
            indices, single = self._greedy(observation)
        else:
            observations, single = self._observations(observation)
            indices = np.array([
                self.select_action_index(row, self.config.epsilon_end)
                for row in observations.cpu().numpy()
            ])
        actions = self.action_grid[indices].reshape(-1, 1).astype(np.float32)
        return (actions[0] if single else actions), None

    def save(self, path):
        """Lưu mạng và optimizer. Replay buffer không lưu: đây không phải resume đầy đủ."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": asdict(self.config), "seed": self.seed,
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "update_count": self.update_count,
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Nạp mô hình để dự đoán; chỉ chứa tensor và dữ liệu cấu hình cơ bản."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(DDQNConfig(**checkpoint["config"]), checkpoint["seed"], device)
        agent.online.load_state_dict(checkpoint["online"])
        agent.target.load_state_dict(checkpoint["target"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.update_count = checkpoint["update_count"]
        return agent
