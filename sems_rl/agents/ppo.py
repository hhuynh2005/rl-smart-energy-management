"""Thuật toán PPO-Clip tự viết (PyTorch) và giao diện tương thích SB3.

Tác giả phụ trách: Nguyễn Tùng Dương (Thuật toán PPO & Pipeline đánh giá).

Thứ tự cuộn chuột thuyết trình từ trên xuống dưới, ánh xạ 1-1 với PPO_image.png:
  0. PPOConfig & linear_lr_schedule          : Siêu tham số và lịch giảm tốc độ học.
  1. [Line 1] PolicyNetwork & ValueNetwork   : Khởi tạo tham số theta_0 (Actor) và phi_0 (Critic).
  2. [Line 3-5] RolloutBuffer                : Lưu quỹ đạo D_k, tính R_hat_t và A_hat_t (GAE).
  3. [Line 1-8] PPOAgent                     : Chu trình hoàn chỉnh act -> GAE -> update_policy (Line 6) -> update_value (Line 7).
  4. PPOAgentWrapper & load_ppo_model        : Tương thích checkpoint SB3 (.zip) và PyTorch tự viết (.pt).
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


# =============================================================================
# PHẦN 0: CẤU HÌNH SIÊU THAM SỐ & HÀM TIỆN ÍCH CHUNG
# =============================================================================


@dataclass
class PPOConfig:
    """Siêu tham số PPO-Clip chuẩn hóa cho cả hai backend 'custom' (PyTorch) và 'sb3'."""

    algorithm: str = "ppo"
    backend: str = "sb3"
    observation_dim: int = 7
    action_dim: int = 1
    net_arch: Dict[str, List[int]] = field(
        default_factory=lambda: {"pi": [64, 64], "vf": [64, 64]}
    )
    activation: str = "tanh"
    n_envs: int = 4
    n_steps: int = 480
    batch_size: int = 64
    n_epochs: int = 10
    learning_rate: float = 3e-4
    lr_schedule: str = "constant"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = None
    normalize_reward: bool = False
    normalize_advantage: bool = True
    clip_action_eval: bool = True
    use_sde: bool = False
    sde_sample_freq: int = -1
    log_std_init: float = 0.0

    def __post_init__(self) -> None:
        if self.backend.lower() not in ("sb3", "custom"):
            raise ValueError("backend chỉ hỗ trợ 'sb3' hoặc 'custom'.")
        self.backend = self.backend.lower()
        if self.backend == "custom" and self.use_sde:
            raise ValueError(
                "backend='custom' cài đặt chính sách Gaussian chuẩn theo PPO_image.png nên không dùng use_sde=True; "
                "hãy chọn configs/ppo_custom.yaml hoặc --backend sb3."
            )
        if min(self.observation_dim, self.action_dim, self.n_envs, self.n_steps, self.batch_size, self.n_epochs) < 1:
            raise ValueError("Các tham số kích thước và số bước phải dương.")
        rollout_size = self.n_envs * self.n_steps
        if self.batch_size > rollout_size:
            raise ValueError(
                f"batch_size ({self.batch_size}) không được lớn hơn n_envs * n_steps ({rollout_size})."
            )
        if self.activation.lower() not in ("tanh", "relu"):
            raise ValueError("activation chỉ hỗ trợ 'tanh' hoặc 'relu'.")
        if self.lr_schedule.lower() not in ("constant", "linear"):
            raise ValueError("lr_schedule chỉ hỗ trợ 'constant' hoặc 'linear'.")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma và gae_lambda phải nằm trong [0, 1].")
        if self.learning_rate <= 0 or self.clip_range <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate, clip_range và max_grad_norm phải dương.")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl phải dương hoặc null.")
        if self.ent_coef < 0 or self.vf_coef < 0:
            raise ValueError("ent_coef và vf_coef không được âm.")
        if self.sde_sample_freq != -1 and self.sde_sample_freq < 1:
            raise ValueError("sde_sample_freq phải bằng -1 hoặc số nguyên dương >= 1.")
        if not isinstance(self.net_arch, dict) or not {"pi", "vf"}.issubset(self.net_arch.keys()):
            raise ValueError("net_arch phải là dict chứa cả hai khóa 'pi' và 'vf'.")
        for branch in ("pi", "vf"):
            layers = self.net_arch[branch]
            if not isinstance(layers, list) or not layers or any(int(units) < 1 for units in layers):
                raise ValueError(f"net_arch['{branch}'] phải là danh sách các số nguyên dương.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def activation_fn(self) -> type[nn.Module]:
        return nn.Tanh if self.activation.lower() == "tanh" else nn.ReLU


def linear_lr_schedule(initial_lr: float, min_ratio: float = 0.1) -> Callable[[float], float]:
    """Lịch giảm tuyến tính theo tiến độ còn lại `progress_remaining` in [1 -> 0]."""

    def _schedule(progress_remaining: float) -> float:
        factor = min_ratio + (1.0 - min_ratio) * max(0.0, float(progress_remaining))
        return float(initial_lr * factor)

    return _schedule


def _init_orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _build_mlp(input_dim: int, hidden_dims: List[int], activation_cls: type[nn.Module]) -> nn.Sequential:
    """Xây dựng chuỗi lớp tuyến tính + hàm kích hoạt, khởi tạo trực giao cho PPO."""
    layers: List[nn.Module] = []
    prev_dim = int(input_dim)
    for units in hidden_dims:
        linear = _init_orthogonal(nn.Linear(prev_dim, int(units)), gain=float(np.sqrt(2.0)))
        layers.extend([linear, activation_cls()])
        prev_dim = int(units)
    return nn.Sequential(*layers)


def _validate_observations(observation: np.ndarray, expected_dim: int) -> Tuple[np.ndarray, bool]:
    values = np.asarray(observation, dtype=np.float32)
    if values.ndim not in (1, 2) or values.shape[-1] != expected_dim:
        raise ValueError(f"Quan sát phải có dạng ({expected_dim},) hoặc (batch, {expected_dim}).")
    if not np.isfinite(values).all():
        raise ValueError("Quan sát đầu vào chứa NaN hoặc vô cực.")
    return values, values.ndim == 1


# =============================================================================
# PHẦN 1: [PPO-Clip Line 1] MẠNG POLICY pi_theta VÀ VALUE FUNCTION V_phi
# =============================================================================


class PolicyNetwork(nn.Module):
    """[PPO-Clip Line 1] Mạng Actor pi_theta(a | s) = N(mu_theta(s), sigma_theta)."""

    def __init__(self, config: PPOConfig):
        super().__init__()
        pi_dims = [int(u) for u in config.net_arch["pi"]]
        self.backbone = _build_mlp(config.observation_dim, pi_dims, config.activation_fn())
        self.mean_head = _init_orthogonal(nn.Linear(pi_dims[-1], config.action_dim), gain=0.01)
        self.log_std = nn.Parameter(
            torch.full((config.action_dim,), float(config.log_std_init), dtype=torch.float32)
        )

    def distribution(self, observations: torch.Tensor) -> Normal:
        mean = self.mean_head(self.backbone(observations))
        std = torch.exp(torch.clamp(self.log_std, -20.0, 2.0)).expand_as(mean)
        return Normal(mean, std)

    def sample(self, observations: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(observations)
        actions = dist.mean if deterministic else dist.sample()
        log_probs = dist.log_prob(actions).sum(dim=-1)
        return actions, log_probs

    def evaluate(self, observations: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tính log pi_theta(a_t | s_t) và entropy của pi_theta(. | s_t) phục vụ Line 6."""
        dist = self.distribution(observations)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy


class ValueNetwork(nn.Module):
    """[PPO-Clip Line 1] Mạng Critic V_phi(s) ước lượng giá trị trạng thái."""

    def __init__(self, config: PPOConfig):
        super().__init__()
        vf_dims = [int(u) for u in config.net_arch["vf"]]
        self.backbone = _build_mlp(config.observation_dim, vf_dims, config.activation_fn())
        self.value_head = _init_orthogonal(nn.Linear(vf_dims[-1], 1), gain=1.0)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.backbone(observations)).squeeze(-1)


# =============================================================================
# PHẦN 2: [PPO-Clip Line 3, 4, 5] BỘ ĐỆM QUỸ ĐẠO D_k & TÍNH R_hat_t, A_hat_t
# =============================================================================


class RolloutBatch(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class RolloutBuffer:
    """Bộ đệm on-policy D_k cho n_envs môi trường song song, lưu n_steps bước mỗi iteration."""

    def __init__(self, config: PPOConfig, seed: int = 0):
        self.n_steps = int(config.n_steps)
        self.n_envs = int(config.n_envs)
        self.obs_dim = int(config.observation_dim)
        self.action_dim = int(config.action_dim)
        self.gamma = float(config.gamma)
        self.gae_lambda = float(config.gae_lambda)
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        self.full = False
        self.reset()

    def reset(self) -> None:
        """Xóa dữ liệu cũ của iteration k-1 trước khi thu thập D_k mới (on-policy)."""
        self.observations = np.zeros((self.n_steps, self.n_envs, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.n_steps, self.n_envs, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.values = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.returns = np.zeros((self.n_steps, self.n_envs), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
    ) -> None:
        """[PPO-Clip Line 3] Ghi 1 bước (s_t, a_t, r_t, d_t, V_{phi_k}(s_t), log pi_{theta_k}(a_t|s_t)) vào D_k."""
        if self.pos >= self.n_steps:
            raise RuntimeError("RolloutBuffer đã đầy; cần reset() trước khi thêm bước mới.")
        self.observations[self.pos] = np.asarray(obs, dtype=np.float32)
        self.actions[self.pos] = np.asarray(action, dtype=np.float32).reshape(self.n_envs, self.action_dim)
        self.rewards[self.pos] = np.asarray(reward, dtype=np.float32).reshape(self.n_envs)
        self.episode_starts[self.pos] = np.asarray(episode_start, dtype=np.float32).reshape(self.n_envs)
        self.values[self.pos] = np.asarray(value, dtype=np.float32).reshape(self.n_envs)
        self.log_probs[self.pos] = np.asarray(log_prob, dtype=np.float32).reshape(self.n_envs)
        self.pos += 1
        self.full = self.pos == self.n_steps

    def compute_returns_and_advantages(self, last_values: np.ndarray, dones: np.ndarray) -> None:
        """[PPO-Clip Line 4 & 5] Tính rewards-to-go R_hat_t và GAE advantage A_hat_t theo V_{phi_k}.

        Duyệt ngược t = T-1 -> 0:
          delta_t = r_t + gamma * (1 - done_{t+1}) * V_{phi_k}(s_{t+1}) - V_{phi_k}(s_t)
          A_hat_t = delta_t + gamma * gae_lambda * (1 - done_{t+1}) * A_hat_{t+1}
          R_hat_t = A_hat_t + V_{phi_k}(s_t)
        Khi gae_lambda = 1.0, R_hat_t trùng chính xác với tổng thưởng chiết khấu có bootstrap.
        """
        if not self.full:
            raise RuntimeError("RolloutBuffer chưa thu thập đủ n_steps trước khi tính GAE.")

        last_vals = np.asarray(last_values, dtype=np.float32).reshape(self.n_envs)
        last_dones = np.asarray(dones, dtype=np.float32).reshape(self.n_envs)

        # [PPO-Clip Line 4 & 5] Tính advantage A_hat_t (GAE) theo V_{phi_k} và R_hat_t = A_hat_t + V_{phi_k}(s_t)
        last_gae = np.zeros(self.n_envs, dtype=np.float32)
        for step in reversed(range(self.n_steps)):
            if step == self.n_steps - 1:
                next_non_terminal = 1.0 - last_dones
                next_values = last_vals
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            delta = self.rewards[step] + self.gamma * next_values * next_non_terminal - self.values[step]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            self.advantages[step] = last_gae

        self.returns = self.advantages + self.values

    def minibatches(self, batch_size: int, device: torch.device) -> Iterator[RolloutBatch]:
        """Trộn ngẫu nhiên (n_steps * n_envs) mẫu và chia thành các minibatch."""
        if not self.full:
            raise RuntimeError("RolloutBuffer chưa đầy để lấy minibatch.")
        total = self.n_steps * self.n_envs
        obs_flat = self.observations.reshape(total, self.obs_dim)
        act_flat = self.actions.reshape(total, self.action_dim)
        val_flat = self.values.reshape(total)
        logp_flat = self.log_probs.reshape(total)
        adv_flat = self.advantages.reshape(total)
        ret_flat = self.returns.reshape(total)

        indices = self.rng.permutation(total)
        for start in range(0, total, int(batch_size)):
            idx = indices[start : start + int(batch_size)]
            yield RolloutBatch(
                observations=torch.as_tensor(obs_flat[idx], dtype=torch.float32, device=device),
                actions=torch.as_tensor(act_flat[idx], dtype=torch.float32, device=device),
                old_values=torch.as_tensor(val_flat[idx], dtype=torch.float32, device=device),
                old_log_probs=torch.as_tensor(logp_flat[idx], dtype=torch.float32, device=device),
                advantages=torch.as_tensor(adv_flat[idx], dtype=torch.float32, device=device),
                returns=torch.as_tensor(ret_flat[idx], dtype=torch.float32, device=device),
            )


# =============================================================================
# PHẦN 3: [PPO-Clip Line 1 -> 8] BỘ ĐIỀU KHIỂN PPOAgent (TÁCH RIÊNG ACTOR & CRITIC)
# =============================================================================


class PPOAgent:
    """Cài đặt tường minh PPO-Clip bằng PyTorch để ánh xạ 1-1 với PPO_image.png."""

    def __init__(self, config: Optional[PPOConfig] = None, seed: int = 0, device: str = "cpu"):
        self.config = config or PPOConfig(backend="custom")
        if self.config.use_sde:
            raise ValueError(
                "PPOAgent (custom) cài đặt chính sách Gaussian chuẩn theo PPO_image.png; "
                "hãy đặt use_sde=false (configs/ppo_custom.yaml) hoặc dùng --backend sb3."
            )
        self.seed = int(seed)
        self.device = torch.device(device)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        # [Line 1] Khởi tạo tham số policy theta_0 và value function phi_0
        self.policy = PolicyNetwork(self.config).to(self.device)
        self.value_fn = ValueNetwork(self.config).to(self.device)

        # Tách riêng optimizer cho theta (Line 6) và phi (Line 7) đúng theo mã giả
        self.actor_optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.value_fn.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self.lr_scheduler = (
            linear_lr_schedule(self.config.learning_rate)
            if self.config.lr_schedule.lower() == "linear"
            else None
        )
        self.buffer = RolloutBuffer(self.config, seed=self.seed)
        self.update_count = 0

    def _current_lr(self, progress_remaining: float) -> float:
        if self.lr_scheduler is None:
            return float(self.config.learning_rate)
        return float(self.lr_scheduler(progress_remaining))

    def _set_optimizer_lr(self, optimizer: torch.optim.Optimizer, lr: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = lr

    @torch.no_grad()
    def act(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """[Line 3] Chạy pi_k = pi(theta_k) lấy mẫu hành động và V_{phi_k}(s_t) khi thu thập D_k.

        Trả về (raw_actions, env_actions, values, log_probs):
        - raw_actions: hành động Gaussian chưa clip (lưu vào buffer để khớp log_prob).
        - env_actions: hành động đã clip về [-1, 1] gửi tới môi trường.
        """
        obs_arr, single = _validate_observations(observations, self.config.observation_dim)
        obs_tensor = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        if single:
            obs_tensor = obs_tensor.unsqueeze(0)

        self.policy.eval()
        self.value_fn.eval()
        actions_t, log_probs_t = self.policy.sample(obs_tensor, deterministic=False)
        values_t = self.value_fn(obs_tensor)

        raw_actions = actions_t.cpu().numpy().astype(np.float32)
        env_actions = np.clip(raw_actions, -1.0, 1.0).astype(np.float32)
        values = values_t.cpu().numpy().astype(np.float32)
        log_probs = log_probs_t.cpu().numpy().astype(np.float32)
        if single:
            return raw_actions[0], env_actions[0], values[0:1], log_probs[0:1]
        return raw_actions, env_actions, values, log_probs

    @torch.no_grad()
    def predict_value(self, observations: np.ndarray) -> Union[float, np.ndarray]:
        """Dự đoán V_{phi_k}(s) cho bootstrap cuối ngày hoặc cuối rollout."""
        obs_arr, single = _validate_observations(observations, self.config.observation_dim)
        obs_tensor = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        if single:
            obs_tensor = obs_tensor.unsqueeze(0)
        self.value_fn.eval()
        values = self.value_fn(obs_tensor).cpu().numpy().astype(np.float32)
        return float(values[0]) if single else values

    def compute_returns_and_advantages(self, last_values: np.ndarray, dones: np.ndarray) -> None:
        """[Line 4 & 5] Tính rewards-to-go R_hat_t và advantage A_hat_t trên D_k."""
        self.buffer.compute_returns_and_advantages(last_values=last_values, dones=dones)

    def update_policy(self, progress_remaining: float = 1.0) -> Dict[str, float]:
        """[PPO-Clip Line 6] Cập nhật theta_{k+1} = arg max_theta E[min(ratio * A, g(eps, A))] bằng Adam."""
        self.policy.train()
        lr = self._current_lr(progress_remaining)
        self._set_optimizer_lr(self.actor_optimizer, lr)

        pg_losses: List[float] = []
        entropy_losses: List[float] = []
        approx_kls: List[float] = []
        clip_fractions: List[float] = []

        continue_training = True
        for _ in range(self.config.n_epochs):
            for batch in self.buffer.minibatches(self.config.batch_size, self.device):
                advantages = batch.advantages
                if self.config.normalize_advantage and advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                log_probs, entropy = self.policy.evaluate(batch.observations, batch.actions)
                log_ratio = log_probs - batch.old_log_probs
                ratio = torch.exp(log_ratio)

                # Mục tiêu PPO-Clip: min(ratio * A, g(clip_range, A))
                surr1 = ratio * advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range
                ) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -entropy.mean()
                actor_loss = policy_loss + self.config.ent_coef * entropy_loss

                with torch.no_grad():
                    approx_kl = float(torch.mean((ratio - 1.0) - log_ratio).item())
                    clip_frac = float(
                        torch.mean((torch.abs(ratio - 1.0) > self.config.clip_range).float()).item()
                    )

                approx_kls.append(approx_kl)
                if self.config.target_kl is not None and approx_kl > 1.5 * self.config.target_kl:
                    continue_training = False
                    break

                pg_losses.append(float(policy_loss.item()))
                entropy_losses.append(float(entropy_loss.item()))
                clip_fractions.append(clip_frac)

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()

            if not continue_training:
                break

        std_val = float(torch.exp(torch.clamp(self.policy.log_std, -20.0, 2.0)).mean().item())
        return {
            "train/policy_gradient_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "train/entropy_loss": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
            "train/approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "train/clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            "train/std": std_val,
            "train/learning_rate": lr,
        }

    def update_value(self, progress_remaining: float = 1.0) -> Dict[str, float]:
        """[PPO-Clip Line 7] Khớp hàm giá trị V_phi(s_t) -> R_hat_t bằng hồi quy MSE."""
        self.value_fn.train()
        lr = self._current_lr(progress_remaining)
        self._set_optimizer_lr(self.critic_optimizer, lr)

        value_losses: List[float] = []
        for _ in range(self.config.n_epochs):
            for batch in self.buffer.minibatches(self.config.batch_size, self.device):
                values_pred = self.value_fn(batch.observations)
                value_loss = F.mse_loss(values_pred, batch.returns)
                value_losses.append(float(value_loss.item()))

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.value_fn.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()

        y_true = self.buffer.returns.reshape(-1)
        y_pred = self.buffer.values.reshape(-1)
        var_y = float(np.var(y_true))
        explained_var = float(1.0 - np.var(y_true - y_pred) / var_y) if var_y > 1e-8 else 0.0
        return {
            "train/value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "train/explained_variance": explained_var,
        }

    def update(self, progress_remaining: float = 1.0) -> Dict[str, float]:
        """Thực hiện trọn vẹn một vòng cập nhật Actor (Line 6) rồi Critic (Line 7)."""
        policy_metrics = self.update_policy(progress_remaining=progress_remaining)
        value_metrics = self.update_value(progress_remaining=progress_remaining)
        self.update_count += 1
        metrics = {**policy_metrics, **value_metrics}
        if not all(np.isfinite(val) for val in metrics.values()):
            raise FloatingPointError(f"PPO (custom) gặp giá trị không hữu hạn: {metrics}")
        return metrics

    @torch.no_grad()
    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        """Giao diện suy luận chuẩn hóa (action, None) tương thích evaluate_all.py & SB3."""
        obs_arr, single = _validate_observations(observation, self.config.observation_dim)
        obs_tensor = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        if single:
            obs_tensor = obs_tensor.unsqueeze(0)

        self.policy.eval()
        actions_t, _ = self.policy.sample(obs_tensor, deterministic=deterministic)
        action_arr = actions_t.cpu().numpy().astype(np.float32)
        if self.config.clip_action_eval:
            action_arr = np.clip(action_arr, -1.0, 1.0).astype(np.float32)
        return (action_arr[0] if single else action_arr), None

    def save(self, path: Union[str, Path], include_optimizers: bool = True) -> None:
        """Lưu trọng số theta (policy), phi (value_fn), hai optimizer (tùy chọn) và cấu hình (.pt)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "config": self.config.to_dict(),
            "seed": self.seed,
            "policy": self.policy.state_dict(),
            "value_fn": self.value_fn.state_dict(),
            "update_count": self.update_count,
        }
        if include_optimizers:
            payload["actor_optimizer"] = self.actor_optimizer.state_dict()
            payload["critic_optimizer"] = self.critic_optimizer.state_dict()
        torch.save(payload, target)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "cpu") -> "PPOAgent":
        """Nạp checkpoint .pt của PPOAgent tự viết phục vụ suy luận và kiểm thử."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(PPOConfig(**checkpoint["config"]), seed=int(checkpoint["seed"]), device=device)
        agent.policy.load_state_dict(checkpoint["policy"])
        agent.value_fn.load_state_dict(checkpoint["value_fn"])
        if "actor_optimizer" in checkpoint:
            agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        if "critic_optimizer" in checkpoint:
            agent.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        agent.update_count = int(checkpoint.get("update_count", 0))
        return agent


# =============================================================================
# PHẦN 4: LỚP BỌC & NẠP MÔ HÌNH TƯƠNG THÍCH SB3 (.zip) VÀ CUSTOM (.pt)
# =============================================================================


class PPOAgentWrapper:
    """Bọc SB3 PPO để chuẩn hóa giao diện predict(obs, deterministic=True) và clip [-1, 1]."""

    def __init__(self, model: Any, clip_action: bool = True):
        self.model = model
        self.clip_action = clip_action

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        values = np.asarray(observation, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Quan sát đầu vào chứa NaN hoặc vô cực.")
        action, state = self.model.predict(values, deterministic=deterministic)
        action_arr = np.asarray(action, dtype=np.float32)
        if self.clip_action:
            action_arr = np.clip(action_arr, -1.0, 1.0)
        return action_arr, state

    def save(self, path: Union[str, Path]) -> None:
        self.model.save(path)


def load_ppo_model(
    run_dir: Union[str, Path], device: str = "cpu"
) -> Union[PPOAgent, PPOAgentWrapper]:
    """Tự động nạp checkpoint best.pt (PyTorch custom) hoặc best.zip (SB3) của PPO."""
    import json

    run_path = Path(run_dir)
    pt_path = run_path / "best.pt"
    if pt_path.is_file():
        return PPOAgent.load(pt_path, device=device)

    zip_path = run_path / "best.zip"
    if zip_path.is_file():
        from stable_baselines3 import PPO

        clip_eval = True
        meta_path = run_path / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            clip_eval = bool(meta.get("settings", {}).get("agent", {}).get("clip_action_eval", True))
        model = PPO.load(zip_path, device=device)
        return PPOAgentWrapper(model, clip_action=clip_eval)

    raise FileNotFoundError(f"Không tìm thấy checkpoint best.pt hoặc best.zip tại {run_path}")
