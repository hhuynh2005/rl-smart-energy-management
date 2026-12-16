"""Double Deep Q-Learning (kèm Dueling) bằng PyTorch cho SEMS-RL.

Bám sát mã giả **Algorithm Double Deep Q-learning** (`Require` & `Dòng 1–23`):
- Phần 1 (`DDQNConfig`, `DuelingQNetwork`, `ReplayBuffer`): khai báo tham số `Require`, mạng Q và bộ nhớ D.
- Phần 2 (`DDQNAgent.__init__` -> `train` -> `select_action_index` -> `compute_target` -> `update` -> `hard_update`):
  xếp liền mạch từ trên xuống dưới đúng thứ tự **Dòng 1 -> Dòng 23** của mã giả để đọc/thuyết trình một mạch.
- Phần 3 (cuối file): các hàm phụ trợ tích hợp Dashboard 3D, `evaluate_ddqn.py`, `save`/`load` và `test_ddqn.py`.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ==============================================================================
# PHẦN 1: THAM SỐ (Require), MẠNG Q VÀ BỘ NHỚ D
# ==============================================================================


@dataclass
class DDQNConfig:
    """[Require] Các siêu tham số của Algorithm Double Deep Q-learning."""

    observation_dim: int = 7
    num_actions: int = 11
    hidden_size: int = 256
    learning_rate: float = 1e-4         # α ∈ (0, 1]
    gamma: float = 0.99                 # γ ∈ (0, 1]
    tau: float = 0.005                  # Dùng cho soft_update() (tương thích test_ddqn.py)
    target_update_interval: int = 1_000 # C: tần suất reset target network θ⁻ <- θ
    batch_size: int = 256               # B: kích thước minibatch
    buffer_size: int = 200_000          # N: dung lượng tối đa của replay buffer D
    learning_starts: int = 5_000        # Số bước thu thập mẫu trước khi cập nhật θ
    epsilon_start: float = 1.0          # ε ban đầu (Dòng 7)
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    grad_clip_norm: float = 10.0
    double: bool = True                 # [Dòng 15] True = Double DQN
    dueling: bool = True                # Tách V(s) + A(s, a) - mean A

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
        if self.epsilon_decay_steps < 1 or self.target_update_interval < 1:
            raise ValueError("Số bước giảm epsilon và chu kỳ C phải dương.")


def build_action_grid(num_actions):
    """Chia [-1, 1] thành K mức đều nhau; k ở giữa là pin nghỉ (0.0)."""
    return np.linspace(-1.0, 1.0, int(num_actions), dtype=np.float32)


class DuelingQNetwork(nn.Module):
    """[Require] Hàm khả vi Q(s, a; θ): S × A -> R."""

    def __init__(self, config=None, state_dim=7, num_actions=11, hidden_size=256, dueling=True):
        super().__init__()
        if not isinstance(config, DDQNConfig):
            config = DDQNConfig(
                observation_dim=state_dim, num_actions=num_actions,
                hidden_size=hidden_size, dueling=dueling,
            )
        self.dueling = config.dueling
        self.trunk = nn.Sequential(
            nn.Linear(config.observation_dim, config.hidden_size), nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size), nn.ReLU(),
        )
        self.value_head = nn.Linear(config.hidden_size, 1) if config.dueling else None
        self.output_head = nn.Linear(config.hidden_size, config.num_actions)

    def heads(self, observations):
        """Trả (V(s), A(s, a)) khi dueling=True."""
        if not self.dueling:
            raise ValueError("Mạng không dùng Dueling nên không tách được V và A.")
        features = self.trunk(observations)
        return self.value_head(features), self.output_head(features)

    def forward(self, observations):
        if not self.dueling:
            return self.output_head(self.trunk(observations))
        value, advantage = self.heads(observations)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    """[Dòng 1, 9–13] Replay buffer D dung lượng N lưu bộ (s, a, r, s', d)."""

    def __init__(self, config, seed=0):
        # [Dòng 1] Initialize replay buffer D <- ∅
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
        """[Dòng 9–12] Lưu (s, a, r, s', d) vào D; nếu |D| > N thì bỏ mẫu cũ nhất."""
        # [Dòng 9] Store transition (s, a, r, s', d) in replay buffer D
        i = self.position
        self.observations[i] = observation
        self.actions[i] = int(action_index)
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        self.terminated[i] = terminated

        # [Dòng 10–12] if size of D > N then Remove the oldest transition from D
        # Con trỏ vòng tự ghi đè mẫu cũ nhất tại `position` khi bộ đệm chạm N.
        self.position = (i + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size, device):
        """[Dòng 13] Sample random minibatch of B transitions {(s_i, a_i, r_i, s'_i, d_i)}_{i=1}^B from D."""
        if self.size < batch_size:
            raise ValueError("Replay buffer chưa đủ trải nghiệm để lấy một batch.")
        indices = self.rng.integers(self.size, size=batch_size)
        arrays = (
            self.observations, self.actions, self.rewards,
            self.next_observations, self.terminated,
        )
        return tuple(torch.as_tensor(x[indices], device=device) for x in arrays)

    def push(self, observation, action_index, reward, next_observation, terminated):
        """Alias của add() cho test_ddqn.py."""
        self.add(observation, action_index, reward, next_observation, terminated)


# ==============================================================================
# PHẦN 2: THUẬT TOÁN DOUBLE DEEP Q-LEARNING 
# ==============================================================================


class DDQNAgent:
    """Tác tử Double Deep Q-learning (Dòng 1–23 xếp liền nhau theo đúng thứ tự mã giả)."""

    def __init__(self, config=None, seed=0, device="cpu", **kwargs):
        if not isinstance(config, DDQNConfig):
            aliases = {
                "state_dim": "observation_dim", "n_start": "learning_starts",
                "eps_start": "epsilon_start", "eps_end": "epsilon_end", "n_decay": "epsilon_decay_steps",
            }
            config = DDQNConfig(**{aliases.get(k, k): v for k, v in kwargs.items()})
        self.config = config
        self.device = torch.device(device)
        self.seed = seed
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        # [Dòng 1] Initialize replay buffer D <- ∅
        self.buffer = ReplayBuffer(self.config, seed)
        # [Dòng 2] Randomly initialize Q parameters θ ∈ R^d
        self.online = DuelingQNetwork(self.config).to(self.device)
        # [Dòng 3] Initialize target network parameters θ⁻ <- θ
        self.target = deepcopy(self.online).requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.learning_rate)
        self.action_grid = build_action_grid(self.config.num_actions)
        self.rng = np.random.default_rng(seed)
        self.update_count = 0
        # Alias tương thích test_ddqn.py
        self.replay_buffer, self.q_net, self.target_net = self.buffer, self.online, self.target

    def train(self, env, num_episodes, max_steps_per_episode=None, seed=None):
        """[Dòng 4–23] Vòng lặp chính của Algorithm Double Deep Q-learning."""
        episode_rewards, time_step = [], 0
        discrete_env = isinstance(env.action_space, gym.spaces.Discrete)

        # [Dòng 4] for episode in episodes do
        for ep in range(int(num_episodes)):
            # [Dòng 5] Initialize state s
            state, _ = env.reset(seed=None if seed is None else int(seed) + ep)
            done, ep_step, ep_reward = False, 0, 0.0

            # [Dòng 6] while s is not a terminal state and maximum time steps not exceeded do
            while not done and (max_steps_per_episode is None or ep_step < int(max_steps_per_episode)):
                time_step += 1
                ep_step += 1

                # [Dòng 7] With probability ε select random action a otherwise select a = argmax_a Q(s, a; θ)
                eps = 1.0 if time_step <= self.config.learning_starts else self.epsilon(time_step)
                action = self.select_action_index(state, eps)

                # [Dòng 8] Take action a, observe reward r and next state s'
                env_action = action if discrete_env else np.array([self.action_value(action)], dtype=np.float32)
                next_state, reward, terminated, truncated, _ = env.step(env_action)
                done = bool(terminated or truncated)

                # [Dòng 9–12] Store transition (s, a, r, s', d) in D; if |D| > N remove oldest
                self.buffer.add(state, action, reward, next_state, terminated)

                # [Dòng 13–17] Sample B transitions -> tính Y_i (Double DQN) -> bước gradient cập nhật θ
                if time_step > self.config.learning_starts and self.buffer.size >= self.config.batch_size:
                    self.update(sync_target=False)

                # [Dòng 18] s <- s'
                state = next_state
                ep_reward += float(reward)

                # [Dòng 19–21] if time step t is a multiple of C then Update target network parameters: θ⁻ <- θ
                if time_step % self.config.target_update_interval == 0:
                    self.hard_update()

            # [Dòng 22] end while
            episode_rewards.append(ep_reward)

        # [Dòng 23] end for
        return episode_rewards

    # --- Chi tiết 4 bước gọi từ vòng lặp train() (xếp đúng thứ tự Dòng 7 -> 13..17 -> 20) ---

    def select_action_index(self, observation, epsilon=0.0):
        """[Dòng 7] Với xác suất ε chọn ngẫu nhiên a, ngược lại chọn a = argmax_a Q(s, a; θ)."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.config.num_actions))
        indices, _ = self._greedy(observation)
        return int(indices[0])

    def epsilon(self, step):
        """Lịch giảm tuyến tính ε ∈ (0, 1) cho bước Dòng 7."""
        c = self.config
        if step >= c.epsilon_decay_steps:
            return c.epsilon_end
        return c.epsilon_start - (c.epsilon_start - c.epsilon_end) * (step / c.epsilon_decay_steps)

    def compute_target(self, rewards, next_observations, terminated):
        """[Dòng 14–16] Y_i = r_i + γ Q(s'_i, argmax_{a'} Q(s'_i, a'; θ); θ⁻) nếu d_i=False, else r_i."""
        with torch.no_grad():
            next_target_q = self.target(next_observations)
            if self.config.double:
                # [Dòng 15] Mạng chính θ chọn argmax_{a'}; mạng đích θ⁻ đánh giá giá trị Q
                best = self.online(next_observations).argmax(dim=-1, keepdim=True)
                next_q = next_target_q.gather(1, best)
            else:
                next_q = next_target_q.max(dim=-1, keepdim=True).values
            return rewards + self.config.gamma * (1.0 - terminated) * next_q

    def update(self, sync_target=True):
        """[Dòng 13–17] Lấy B mẫu từ D -> tính Y_i -> bước gradient trên θ (và reset θ⁻ mỗi C bước)."""
        # [Dòng 13] Sample random minibatch of B transitions {(s_i, a_i, r_i, s'_i, d_i)}_{i=1}^B from D
        observations, actions, rewards, next_observations, terminated = self.buffer.sample(
            self.config.batch_size, self.device
        )
        # [Dòng 14–16] Tính Y_i
        targets = self.compute_target(rewards, next_observations, terminated)

        # [Dòng 17] θ <- θ + (α / B) Σ [Y_i - Q(s_i, a_i; θ)] ∇_θ Q(s_i, a_i; θ)
        q = self.online(observations).gather(1, actions.long())
        loss = 0.5 * F.mse_loss(q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=self.config.grad_clip_norm)
        self.optimizer.step()

        # [Dòng 19–21] Khi train_ddqn.py gọi update() độc lập ngoài train()
        self.update_count += 1
        if sync_target and self.update_count % self.config.target_update_interval == 0:
            self.hard_update()

        metrics = {
            "loss": loss.item(), "q_mean": q.mean().item(),
            "td_error_mean": (q - targets).abs().mean().item(),
        }
        if not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(f"DDQN gặp giá trị không hữu hạn: {metrics}")
        return LossMetrics(metrics)

    def hard_update(self):
        """[Dòng 20] Update target network parameters: θ⁻ <- θ."""
        self.target.load_state_dict(self.online.state_dict())

    # ==========================================================================
    # PHẦN 3: TÍCH HỢP MÔI TRƯỜNG, DASHBOARD 3D, LƯU/NẠP & TƯƠNG THÍCH TEST
    # ==========================================================================

    def action_value(self, k):
        """[Dòng 8] Quy đổi chỉ số k -> công suất pin liên tục trong [-1, 1]."""
        return float(self.action_grid[int(k)])

    def _observations(self, observation):
        values = np.asarray(observation, dtype=np.float32)
        if values.ndim not in (1, 2) or values.shape[-1] != self.config.observation_dim:
            raise ValueError("Quan sát phải có dạng (observation_dim,) hoặc (batch, observation_dim).")
        if not np.isfinite(values).all():
            raise ValueError("Quan sát chứa NaN hoặc vô cực.")
        single = values.ndim == 1
        tensor = torch.as_tensor(values, device=self.device)
        return (tensor.unsqueeze(0) if single else tensor), single

    def _greedy(self, observation):
        observations, single = self._observations(observation)
        with torch.no_grad():
            indices = self.online(observations).argmax(dim=-1).cpu().numpy()
        return indices, single

    def predict(self, observation, deterministic=True):
        """Trả (action, None) theo chuẩn pipeline đánh giá (evaluate_ddqn / protocol)."""
        indices, single = self._greedy(observation)
        actions = self.action_grid[indices].reshape(-1, 1).astype(np.float32)
        return (actions[0] if single else actions), None

    def explain(self, observation):
        """Trả Q(s, k), V(s), A(s, k) và chosen_k cho Dashboard và giao diện 3D."""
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

    def q_values(self, observation):
        observations, _ = self._observations(observation)
        with torch.no_grad():
            return self.online(observations)[0].cpu().numpy()

    def save(self, path):
        """Lưu θ (`online`), θ⁻ (`target`), optimizer và cấu hình vào file .pt."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": asdict(self.config), "seed": self.seed,
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "update_count": self.update_count,
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Nạp checkpoint .pt (từ `train_ddqn.py` / `save()`)."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(DDQNConfig(**checkpoint["config"]), checkpoint["seed"], device)
        agent.online.load_state_dict(checkpoint["online"])
        agent.target.load_state_dict(checkpoint["target"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.update_count = checkpoint["update_count"]
        return agent

    def compute_epsilon(self, step):
        """Alias của epsilon() cho test_ddqn.py."""
        return self.epsilon(step)

    def select_action(self, observation, step=0, eval_mode=True):
        """Alias cho test_ddqn.py."""
        return self.select_action_index(observation, 0.0 if eval_mode else self.epsilon(step))

    def soft_update(self, tau=None):
        """Cập nhật mềm θ⁻ <- τ·θ + (1 - τ)·θ⁻ cho test_ddqn.py."""
        tau = self.config.tau if tau is None else tau
        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.lerp_(op.data, tau)


class LossMetrics(dict):
    """Dict chỉ số update hỗ trợ ép float/numpy cho test_ddqn.py."""

    def __float__(self):
        return float(self.get("loss", 0.0))

    def __array__(self, dtype=None, copy=None):
        arr = np.asarray(float(self), dtype=dtype)
        return arr.copy() if copy else arr
