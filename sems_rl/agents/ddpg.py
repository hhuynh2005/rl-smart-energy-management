"""Deep Deterministic Policy Gradient (DDPG) bằng PyTorch — phần việc của Nguyễn Văn Huỳnh.

Cài đặt bám sát từng dòng mã giả OpenAI Spinning Up — Algorithm 1 (DDPG) từ Dòng 1 đến Dòng 18.
Mục đích: phục vụ giải thích mã giả và đối chiếu trực tiếp giữa lý thuyết toán học và code PyTorch
(chưa cần chạy huấn luyện dài hạn).

Sơ đồ đọc file theo thứ tự mã giả:
- Dòng 1–2: Khởi tạo tham số θ, ϕ, replay buffer D và hai mạng đích θ_targ, ϕ_targ  (DDPGAgent.__init__)
- Dòng 4:   Quan sát s, chọn hành động a = clip(μ_θ(s) + ε, a_Low, a_High), ε ~ N    (DDPGAgent.select_action)
- Dòng 11:  Lấy mẫu ngẫu nhiên một batch B = {(s, a, r, s', d)} từ D                (DDPGAgent.update)
- Dòng 12:  Tính mục tiêu y(r, s', d) = r + γ(1 - d) Q_ϕ_targ(s', μ_θ_targ(s'))      (DDPGAgent.compute_target)
- Dòng 13:  Cập nhật Q-function ϕ bằng Gradient Descent (MSE Loss)                   (DDPGAgent.update)
- Dòng 14:  Cập nhật Policy θ bằng Gradient Ascent trên Q_ϕ(s, μ_θ(s))               (DDPGAgent.update)
- Dòng 15:  Cập nhật mềm Polyak cho ϕ_targ và θ_targ với hệ số ρ                     (DDPGAgent.update)
- Dòng 3–18: Vòng lặp tương tác môi trường đầy đủ theo đúng thứ tự                   (run_ddpg)
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class DDPGConfig:
    """Cấu hình siêu tham số cho DDPG trên môi trường MicrogridBessEnv (7 chiều trạng thái, 1 chiều hành động)."""

    observation_dim: int = 7        # Số chiều trạng thái s = [SoC, P_load, P_pv, C_grid, sin_h, cos_h, is_weekday]
    action_dim: int = 1             # Số chiều hành động a ∈ [a_low, a_high]
    action_low: float = -1.0        # a_Low: xả pin tối đa (-50 kW)
    action_high: float = 1.0        # a_High: sạc pin tối đa (+50 kW)
    hidden_size: int = 256          # Số nơ-ron mỗi lớp ẩn của Actor và Critic
    actor_lr: float = 1e-3          # Tốc độ học cho mạng chính sách μ_θ
    critic_lr: float = 1e-3         # Tốc độ học cho mạng giá trị Q_ϕ
    gamma: float = 0.99             # Hệ số chiết khấu tương lai γ
    rho: float = 0.995              # Hệ số Polyak ρ trong ảnh Spinning Up (tương đương τ = 1 - ρ = 0.005)
    noise_std: float = 0.1          # Độ lệch chuẩn nhiễu Gaussian ε ~ N(0, σ²) khi khám phá
    batch_size: int = 256           # Kích thước batch |B|
    buffer_size: int = 200_000      # Dung lượng tối đa của replay buffer D
    learning_starts: int = 5_000    # Số bước thăm dò ban đầu trước khi bắt đầu cập nhật mạng
    updates_per_step: int = 1       # Số lần lặp cập nhật gradient ở dòng 10 mã giả


class DDPGAgent:
    """Tác tử DDPG cài đặt theo đúng thứ tự mã giả OpenAI Spinning Up — Algorithm 1."""

    def __init__(self, config: DDPGConfig = None, seed: int = 0, device: str = "cpu"):
        self.config = config or DDPGConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 1]:
        # Input: initial policy parameters θ, Q-function parameters ϕ,
        #        empty replay buffer D
        # ------------------------------------------------------------------
        self.actor = DDPGActor(self.config).to(self.device)     # Mạng chính sách tất định μ_θ(s)
        self.critic = DDPGCritic(self.config).to(self.device)   # Mạng giá trị Q_ϕ(s, a)
        self.buffer = ReplayBuffer(self.config, seed=seed)      # Bộ nhớ kinh nghiệm rỗng D

        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 2]:
        # Set target parameters equal to main parameters:
        #   θ_targ ← θ
        #   ϕ_targ ← ϕ
        # ------------------------------------------------------------------
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)

        # Khởi tạo bộ tối ưu Adam cho mạng Actor (θ) và Critic (ϕ)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr)

    def select_action(self, observation: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        [MÃ GIẢ DÒNG 4]:
        Observe state s and select action:
            a = clip(μ_θ(s) + ε, a_Low, a_High), where ε ~ N
        """
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)

        # Tính giá trị hành động tất định μ_θ(s)
        with torch.no_grad():
            action = self.actor(obs_tensor).squeeze(0).cpu().numpy()

        # Cộng nhiễu Gaussian ε ~ N(0, noise_std) để khám phá khi tương tác môi trường
        if add_noise:
            epsilon = self.rng.normal(0.0, self.config.noise_std, size=self.config.action_dim)
            action = action + epsilon

        # Cắt (clip) hành động về trong khoảng hợp lệ [a_Low, a_High] = [-1.0, 1.0]
        action = np.clip(action, self.config.action_low, self.config.action_high)
        return action.astype(np.float32)

    def compute_target(
        self,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """
        [MÃ GIẢ DÒNG 12]:
        Compute targets:
            y(r, s', d) = r + γ(1 - d) * Q_{ϕ_targ}(s', μ_{θ_targ}(s'))
        """
        with torch.no_grad():
            # Hành động kế tiếp do mạng Actor đích sinh ra: μ_{θ_targ}(s')
            next_actions = self.actor_target(next_observations)
            # Giá trị Q tại (s', μ_{θ_targ}(s')) do mạng Critic đích đánh giá
            next_q = self.critic_target(next_observations, next_actions)
            # Công thức mục tiêu Bellman cho DDPG (không có thành phần entropy như SAC)
            targets = rewards + self.config.gamma * (1.0 - dones) * next_q
        return targets

    def update(self) -> dict:
        """
        Thực hiện một bước cập nhật gradient tương ứng các dòng 11 → 15 trong mã giả.
        """
        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 11]:
        # Randomly sample a batch of transitions, B = {(s, a, r, s', d)} from D
        # ------------------------------------------------------------------
        observations, actions, rewards, next_observations, dones = self.buffer.sample(
            self.config.batch_size, self.device
        )

        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 12]:
        # Compute targets: y(r, s', d) = r + γ(1 - d) * Q_{ϕ_targ}(s', μ_{θ_targ}(s'))
        # ------------------------------------------------------------------
        targets = self.compute_target(rewards, next_observations, dones)

        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 13]:
        # Update Q-function by one step of gradient descent using:
        #   ∇_ϕ (1 / |B|) * Σ_{(s,a,r,s',d) ∈ B} (Q_ϕ(s, a) - y(r, s', d))²
        # ------------------------------------------------------------------
        q_values = self.critic(observations, actions)
        critic_loss = F.mse_loss(q_values, targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 14]:
        # Update policy by one step of gradient ascent using:
        #   ∇_θ (1 / |B|) * Σ_{s ∈ B} Q_ϕ(s, μ_θ(s))
        # (Trong PyTorch dùng Gradient Descent nên đổi dấu: Loss = -Q_ϕ(s, μ_θ(s)).mean())
        # ------------------------------------------------------------------
        # Đóng băng gradient của Critic để chỉ cập nhật tham số θ của Actor
        self.critic.requires_grad_(False)
        policy_actions = self.actor(observations)
        actor_loss = -self.critic(observations, policy_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        # Mở lại gradient cho Critic cho các lần cập nhật tiếp theo
        self.critic.requires_grad_(True)

        # ------------------------------------------------------------------
        # [MÃ GIẢ DÒNG 15]:
        # Update target networks with (Polyak averaging):
        #   ϕ_targ ← ρ * ϕ_targ + (1 - ρ) * ϕ
        #   θ_targ ← ρ * θ_targ + (1 - ρ) * θ
        # ------------------------------------------------------------------
        rho = self.config.rho
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(rho * target_param.data + (1.0 - rho) * param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(rho * target_param.data + (1.0 - rho) * param.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "q_mean": float(q_values.mean().item()),
        }


def run_ddpg(env, agent: DDPGAgent, total_steps: int = 1000) -> list:
    """
    Vòng lặp chính bám sát toàn bộ thứ tự Dòng 3 → Dòng 18 của mã giả DDPG.
    Lưu ý: chỉ phục vụ minh họa/kiểm tra luồng chạy theo mã giả, không yêu cầu train dài.
    """
    obs, _ = env.reset()
    logs = []

    # [MÃ GIẢ DÒNG 3]: repeat (lặp cho đến khi hội tụ / đủ total_steps)
    for step in range(1, total_steps + 1):

        # [MÃ GIẢ DÒNG 4]: Observe state s and select action a = clip(μ_θ(s) + ε, a_Low, a_High)
        action = agent.select_action(obs, add_noise=True)

        # [MÃ GIẢ DÒNG 5]: Execute a in the environment
        # [MÃ GIẢ DÒNG 6]: Observe next state s', reward r, and done signal d
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated)  # Chỉ terminal thật mới tắt bootstrap tương lai

        # [MÃ GIẢ DÒNG 7]: Store (s, a, r, s', d) in replay buffer D
        agent.buffer.add(obs, action, reward, next_obs, done)
        obs = next_obs

        # [MÃ GIẢ DÒNG 8]: If s' is terminal (hoặc hết 96 bước ngày), reset environment state
        if terminated or truncated:
            obs, _ = env.reset()

        # [MÃ GIẢ DÒNG 9]: if it's time to update then
        if step >= agent.config.learning_starts and agent.buffer.size >= agent.config.batch_size:
            # [MÃ GIẢ DÒNG 10]: for however many updates do
            for _ in range(agent.config.updates_per_step):
                # Thực hiện Dòng 11 → Dòng 15 bên trong agent.update()
                metrics = agent.update()
                logs.append({"step": step, **metrics})
            # [MÃ GIẢ DÒNG 16]: end for
        # [MÃ GIẢ DÒNG 17]: end if

    # [MÃ GIẢ DÒNG 18]: until convergence
    return logs


# ==========================================================================
# CÁC LỚP HỖ TRỢ XÂY DỰNG MẠNG NƠ-RON VÀ BỘ NHỚ ĐỆM (Hỗ trợ Dòng 1)
# ==========================================================================

class DDPGActor(nn.Module):
    """Mạng chính sách tất định μ_θ(s): ánh xạ trực tiếp trạng thái s → hành động a ∈ [a_Low, a_High]."""

    def __init__(self, config: DDPGConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.observation_dim, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.action_dim),
            nn.Tanh(),  # Đưa đầu ra về [-1, 1]
        )
        self.action_low = config.action_low
        self.action_high = config.action_high

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Biến đổi tuyến tính từ [-1, 1] sang [a_Low, a_High]
        raw = self.net(observations)
        return self.action_low + 0.5 * (raw + 1.0) * (self.action_high - self.action_low)


class DDPGCritic(nn.Module):
    """Mạng giá trị hành động Q_ϕ(s, a): nhận (trạng thái s, hành động a) → trả 1 giá trị Q."""

    def __init__(self, config: DDPGConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.observation_dim + config.action_dim, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 1),
        )

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([observations, actions], dim=-1)
        return self.net(x)


class ReplayBuffer:
    """Bộ nhớ kinh nghiệm vòng tròn D lưu bộ 5 phần tử (s, a, r, s', d)."""

    def __init__(self, config: DDPGConfig, seed: int = 0):
        self.capacity = config.buffer_size
        self.rng = np.random.default_rng(seed)
        self.observations = np.zeros((self.capacity, config.observation_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, config.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((self.capacity, config.observation_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        """[MÃ GIẢ DÒNG 7]: Lưu một chuyển trạng thái (s, a, r, s', d) vào bộ nhớ D."""
        i = self.position
        self.observations[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_obs
        self.dones[i] = float(done)
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        """[MÃ GIẢ DÒNG 11]: Rút ngẫu nhiên batch B kích thước batch_size từ D."""
        if self.size < batch_size:
            raise ValueError("Replay buffer chưa đủ mẫu để lấy một batch.")
        indices = self.rng.integers(self.size, size=batch_size)
        arrays = (
            self.observations,
            self.actions,
            self.rewards,
            self.next_observations,
            self.dones,
        )
        return tuple(torch.as_tensor(arr[indices], device=device) for arr in arrays)
