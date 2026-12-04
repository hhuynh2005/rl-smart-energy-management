"""Recurrent PPO (LSTM) dùng Truncated BPTT bằng PyTorch — phần việc của Lý Đình Sơn.

Mã giả: docs/SON-recurrentPPO.md (Algorithm 1 — Recurrent PPO using Truncated BPTT).
Kế hoạch: docs/SON-plan-build-RecurrentPPO.md.

Thứ tự trong file bám theo mã giả: RecurrentPPOConfig -> RecurrentActorCritic (π_θ, V_θ)
-> RecurrentRolloutBuffer (Dòng 3, 5) -> cắt/đệm chuỗi (Dòng 6-13)
-> RecurrentPPOAgent (Dòng 2-4 thu thập, Dòng 14-21 huấn luyện) -> suy luận, lưu/nạp.

Mã giả và vị trí cài đặt (các comment "[Dòng N]" trong file trỏ về bảng này):
 1  for iteration = 1, 2, ... do                         -> train_recurrent_ppo.py (vòng lặp ngoài)
 2    for worker = 1, 2, ..., W do                       -> RecurrentPPOAgent.collect_rollouts (W = n_envs)
 3      Run policy π_θold in environment for T timesteps -> collect_rollouts (T = n_steps), RecurrentRolloutBuffer.add
 4    end for                                            -> collect_rollouts
 5    Compute advantage estimates Â_{1,1}, ..., Â_{T,W}  -> RecurrentRolloutBuffer.compute_returns_and_advantages (GAE)
 6    Split trajectories into episodes                   -> build_sequences (ranh giới episode_start)
 7    if fixed sequence length then                      -> build_sequences (sequence_length là số nguyên)
 8      Split episodes into sequences of fixed length    -> build_sequences
 9    else                                               -> build_sequences (sequence_length = None)
10      sequences = episodes                             -> build_sequences
11    end if
12    Zero pad sequences that are too short              -> pad_sequences (kèm mask 1 = bước thật, 0 = đệm)
13    Select initial hidden states of each sequence      -> select_initial_hidden
14    for epoch do                                       -> RecurrentPPOAgent.train_on_rollout
15      for minibatch = 1..MB with size M <= WT do       -> train_on_rollout (trộn chỉ số chuỗi, ~batch_size bước)
16        Optimize L^mask(θ)                             -> RecurrentPPOAgent.masked_loss + một bước Adam
17      end for
18      if epoch > 0 then                                -> train_on_rollout (cờ recompute_hidden)
19        Recompute hidden states and advantages w.r.t. θ -> RecurrentPPOAgent.recompute_rollout
20      end if
21      θ_old <- θ                                       -> train_on_rollout (cờ update_old_policy_each_epoch)
22    end for
23  end for                                              -> train_recurrent_ppo.py

Ghi chú diễn giải:
- epoch đếm từ 0 nên "epoch > 0" = từ epoch thứ hai trở đi mới tính lại (đúng nghĩa đen).
- Dòng 21 nằm TRONG vòng epoch: sau mỗi epoch log π_old được thay bằng log π_θ hiện tại.
  Đây là khác biệt so với PPO chuẩn; đặt update_old_policy_each_epoch=False để về PPO chuẩn.
- Ở epoch cuối, Dòng 19 và 21 không ảnh hưởng gì (rollout sắp bị bỏ) nên được bỏ qua để đỡ tính toán.
- Hidden state lưu dạng MỘT tensor (4, n_layers, batch, H): chỉ số 0 = h_actor, 1 = c_actor,
  2 = h_critic, 3 = c_critic. Khi shared_lstm=True, hai phần critic không được dùng (luôn bằng 0).
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


# ============================================================================
# Cấu hình
# ============================================================================


@dataclass
class RecurrentPPOConfig:
    """Siêu tham số Recurrent PPO; mặc định trùng configs/recurrent_ppo.yaml."""

    algorithm: str = "recurrent_ppo"
    observation_dim: int = 7
    action_dim: int = 1
    # Mạng
    lstm_hidden_size: int = 64
    n_lstm_layers: int = 1
    shared_lstm: bool = False  # False: actor và critic mỗi bên một LSTM
    mlp_hidden: List[int] = field(default_factory=lambda: [64])
    activation: str = "tanh"
    log_std_init: float = 0.0
    # Rollout [Dòng 2-3]: W = n_envs, T = n_steps
    n_envs: int = 4
    n_steps: int = 480
    # Truncated BPTT [Dòng 7-10, 15]
    sequence_length: Optional[int] = None  # None: sequences = episodes
    batch_size: int = 384  # M, đơn vị BƯỚC, M <= W*T
    n_epochs: int = 10
    # PPO
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = None
    normalize_advantage: bool = True
    # Cờ theo mã giả
    recompute_hidden: bool = True  # [Dòng 18-19]
    update_old_policy_each_epoch: bool = True  # [Dòng 21]; False = PPO chuẩn
    clip_action_eval: bool = True

    def __post_init__(self) -> None:
        sizes = (
            self.observation_dim, self.action_dim, self.lstm_hidden_size, self.n_lstm_layers,
            self.n_envs, self.n_steps, self.batch_size, self.n_epochs,
        )
        if min(sizes) < 1:
            raise ValueError("Các tham số kích thước và số bước phải dương.")
        rollout_size = self.n_envs * self.n_steps
        if self.batch_size > rollout_size:
            raise ValueError(
                f"batch_size ({self.batch_size}) không được lớn hơn n_envs * n_steps ({rollout_size})."
            )
        if self.sequence_length is not None and int(self.sequence_length) < 1:
            raise ValueError("sequence_length phải là null hoặc số nguyên >= 1.")
        if not isinstance(self.mlp_hidden, (list, tuple)) or any(int(u) < 1 for u in self.mlp_hidden):
            raise ValueError("mlp_hidden phải là danh sách số nguyên dương (có thể rỗng).")
        self.mlp_hidden = [int(u) for u in self.mlp_hidden]
        if self.activation.lower() not in ("tanh", "relu"):
            raise ValueError("activation chỉ hỗ trợ 'tanh' hoặc 'relu'.")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma và gae_lambda phải nằm trong [0, 1].")
        if self.learning_rate <= 0 or self.clip_range <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate, clip_range và max_grad_norm phải dương.")
        if self.ent_coef < 0 or self.vf_coef < 0:
            raise ValueError("ent_coef và vf_coef không được âm.")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl phải dương hoặc null.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# Mạng actor-critic hồi quy: π_θ(a | o_{1:t}) và V_θ(o_{1:t})
# ============================================================================


def _mlp(in_dim: int, hidden: Sequence[int], activation: type) -> Tuple[nn.Module, int]:
    layers: List[nn.Module] = []
    last = in_dim
    for units in hidden:
        layers += [nn.Linear(last, units), activation()]
        last = units
    return nn.Sequential(*layers), last


class RecurrentActorCritic(nn.Module):
    """LSTM -> MLP -> mean (actor, Gaussian với log_std độc lập trạng thái) và LSTM -> MLP -> V (critic)."""

    def __init__(self, config: RecurrentPPOConfig):
        super().__init__()
        self.config = config
        H, n_layers = config.lstm_hidden_size, config.n_lstm_layers
        activation = nn.Tanh if config.activation.lower() == "tanh" else nn.ReLU
        self.lstm_actor = nn.LSTM(config.observation_dim, H, num_layers=n_layers)
        self.lstm_critic = (
            None if config.shared_lstm else nn.LSTM(config.observation_dim, H, num_layers=n_layers)
        )
        self.actor_mlp, actor_out = _mlp(H, config.mlp_hidden, activation)
        self.critic_mlp, critic_out = _mlp(H, config.mlp_hidden, activation)
        self.mean_head = nn.Linear(actor_out, config.action_dim)
        self.value_head = nn.Linear(critic_out, 1)
        self.log_std = nn.Parameter(torch.full((config.action_dim,), float(config.log_std_init)))

    def initial_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        """Hidden bằng 0 dạng (4, n_layers, batch, H)."""
        c = self.config
        return torch.zeros(4, c.n_lstm_layers, batch, c.lstm_hidden_size, device=device)

    @staticmethod
    def _run_lstm(
        lstm: nn.LSTM, obs_seq: torch.Tensor, h: torch.Tensor, c: torch.Tensor,
        episode_starts: torch.Tensor,
    ):
        """Chạy LSTM từng bước; reset (h, c) = 0 tại bước có episode_start = 1.

        Trả (outputs (L, B, H), hiddens_before (L, 2, n_layers, B, H), (h, c) cuối).
        hiddens_before[t] là (h, c) TRƯỚC khi reset/xử lý bước t — đúng thứ buffer lưu.
        """
        outputs, before = [], []
        for t in range(obs_seq.shape[0]):
            before.append(torch.stack((h, c)))
            keep = (1.0 - episode_starts[t]).view(1, -1, 1)
            h, c = h * keep, c * keep
            out, (h, c) = lstm(obs_seq[t:t + 1], (h, c))
            outputs.append(out[0])
        return torch.stack(outputs), torch.stack(before), (h, c)

    def forward_sequence(
        self, obs_seq: torch.Tensor, hidden: torch.Tensor, episode_starts: torch.Tensor,
    ):
        """obs_seq (L, B, D), hidden (4, n_layers, B, H), episode_starts (L, B).

        Trả mean (L, B, A), value (L, B), hiddens_before (L, 4, n_layers, B, H), hidden cuối.
        """
        pi_out, pi_before, (h_pi, c_pi) = self._run_lstm(
            self.lstm_actor, obs_seq, hidden[0], hidden[1], episode_starts
        )
        if self.lstm_critic is None:
            vf_out = pi_out
            vf_before = torch.zeros_like(pi_before)
            h_vf, c_vf = torch.zeros_like(h_pi), torch.zeros_like(c_pi)
        else:
            vf_out, vf_before, (h_vf, c_vf) = self._run_lstm(
                self.lstm_critic, obs_seq, hidden[2], hidden[3], episode_starts
            )
        mean = self.mean_head(self.actor_mlp(pi_out))
        value = self.value_head(self.critic_mlp(vf_out)).squeeze(-1)
        hiddens_before = torch.cat((pi_before, vf_before), dim=1)
        final_hidden = torch.stack((h_pi, c_pi, h_vf, c_vf))
        return mean, value, hiddens_before, final_hidden

    def distribution(self, mean: torch.Tensor) -> Normal:
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def step(self, obs: torch.Tensor, hidden: torch.Tensor, episode_starts: torch.Tensor):
        """Một bước cho B môi trường: obs (B, D) -> (dist, value (B,), hidden mới)."""
        mean, value, _, new_hidden = self.forward_sequence(
            obs.unsqueeze(0), hidden, episode_starts.unsqueeze(0)
        )
        return self.distribution(mean[0]), value[0], new_hidden

    def evaluate_actions(
        self, obs_seq: torch.Tensor, actions: torch.Tensor, hidden0: torch.Tensor,
        episode_starts: torch.Tensor,
    ):
        """log π_θ(a_t | ...), entropy, V_θ cho mọi bước của các chuỗi, dạng (L, B)."""
        mean, value, _, _ = self.forward_sequence(obs_seq, hidden0, episode_starts)
        dist = self.distribution(mean)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), value


# ============================================================================
# [Dòng 3, 5] Bộ nhớ rollout T x W và GAE
# ============================================================================


class RecurrentRolloutBuffer:
    """Lưu T bước của W worker; mọi mảng có hai trục đầu là (T, W)."""

    def __init__(self, config: RecurrentPPOConfig):
        self.config = config
        T, W, D, A = config.n_steps, config.n_envs, config.observation_dim, config.action_dim
        hidden_shape = (4, config.n_lstm_layers, W, config.lstm_hidden_size)
        self.observations = np.zeros((T, W, D), np.float32)
        self.actions = np.zeros((T, W, A), np.float32)  # hành động CHƯA cắt, dùng cho log-prob
        self.rewards = np.zeros((T, W), np.float32)
        self.episode_starts = np.zeros((T, W), np.float32)  # 1: o_t là bước đầu của episode
        self.values = np.zeros((T, W), np.float32)
        self.log_probs = np.zeros((T, W), np.float32)  # log π_θold(a_t | ...)
        # Hidden TRƯỚC khi xử lý bước t (chưa reset): (T, 4, n_layers, W, H)
        self.hiddens = np.zeros((T, *hidden_shape), np.float32)
        # Hết ngày (truncated): bootstrap r_t += γ V(o_final) — giống SB3 PPO
        self.truncated = np.zeros((T, W), np.float32)
        self.bootstrap_observations = np.zeros((T, W, D), np.float32)
        self.bootstrap_values = np.zeros((T, W), np.float32)
        # Sau bước T
        self.last_observations = np.zeros((W, D), np.float32)
        self.last_episode_starts = np.zeros(W, np.float32)
        self.final_hidden = np.zeros(hidden_shape, np.float32)
        self.last_values = np.zeros(W, np.float32)
        self.advantages = np.zeros((T, W), np.float32)
        self.returns = np.zeros((T, W), np.float32)
        self.pos = 0

    def reset(self) -> None:
        self.pos = 0
        self.truncated[:] = 0.0
        self.bootstrap_observations[:] = 0.0
        self.bootstrap_values[:] = 0.0

    def add(self, obs, action, reward, episode_start, value, log_prob, hidden) -> None:
        """[Dòng 3] Lưu một bước của cả W worker."""
        t = self.pos
        self.observations[t] = obs
        self.actions[t] = action
        self.rewards[t] = reward
        self.episode_starts[t] = episode_start
        self.values[t] = value
        self.log_probs[t] = log_prob
        self.hiddens[t] = hidden
        self.pos += 1

    @property
    def full(self) -> bool:
        return self.pos == self.config.n_steps

    def compute_returns_and_advantages(self) -> None:
        """[Dòng 5] GAE(γ, λ):
            δ_t = r_t + γ V_{t+1} (1 - done_{t+1}) - V_t
            Â_t = δ_t + γ λ (1 - done_{t+1}) Â_{t+1};   R_t = Â_t + V_t
        với done_{t+1} = episode_start_{t+1}; r_t đã cộng γ V(o_final) nếu bước t hết ngày.
        """
        gamma, lam = self.config.gamma, self.config.gae_lambda
        rewards = self.rewards + gamma * self.truncated * self.bootstrap_values
        last_gae = np.zeros(self.config.n_envs, np.float32)
        for t in reversed(range(self.config.n_steps)):
            if t == self.config.n_steps - 1:
                next_non_terminal = 1.0 - self.last_episode_starts
                next_values = self.last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[t + 1]
                next_values = self.values[t + 1]
            delta = rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae = delta + gamma * lam * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values


# ============================================================================
# [Dòng 6-13] Cắt quỹ đạo thành chuỗi, đệm 0, chọn hidden đầu chuỗi
# ============================================================================


def build_sequences(
    episode_starts: np.ndarray, sequence_length: Optional[int] = None,
) -> List[Tuple[int, int, int]]:
    """Trả danh sách (worker, start, end) với nửa khoảng [start, end) trên trục thời gian.

    episode_starts có dạng (T, W). Một chuỗi không bao giờ vắt qua ranh giới episode.
    """
    T, W = episode_starts.shape
    sequences: List[Tuple[int, int, int]] = []
    for w in range(W):
        # [Dòng 6] Split trajectories into episodes: biên = t=0, mọi t có episode_start=1, và t=T
        # (episode đầu/cuối có thể bị rollout cắt ngang).
        bounds = [0] + [t for t in range(1, T) if episode_starts[t, w] > 0.5] + [T]
        for start, end in zip(bounds[:-1], bounds[1:]):
            if sequence_length is None:
                # [Dòng 9-10] sequences = episodes
                sequences.append((w, start, end))
            else:
                # [Dòng 7-8] Split episodes into sequences of fixed length
                for s in range(start, end, int(sequence_length)):
                    sequences.append((w, s, min(s + int(sequence_length), end)))
    return sequences


def pad_sequences(
    buffer: RecurrentRolloutBuffer, sequences: Sequence[Tuple[int, int, int]], device: torch.device,
) -> Dict[str, torch.Tensor]:
    """[Dòng 12] Zero pad: tensor (L_max, N_seq, ...) cùng mask (1 = bước thật, 0 = đệm)."""
    n = len(sequences)
    max_len = max(end - start for _, start, end in sequences)
    D, A = buffer.config.observation_dim, buffer.config.action_dim
    out = {
        "observations": np.zeros((max_len, n, D), np.float32),
        "actions": np.zeros((max_len, n, A), np.float32),
        "old_log_probs": np.zeros((max_len, n), np.float32),
        "old_values": np.zeros((max_len, n), np.float32),
        "advantages": np.zeros((max_len, n), np.float32),
        "returns": np.zeros((max_len, n), np.float32),
        "episode_starts": np.zeros((max_len, n), np.float32),
        "mask": np.zeros((max_len, n), np.float32),
    }
    sources = {
        "observations": buffer.observations, "actions": buffer.actions,
        "old_log_probs": buffer.log_probs, "old_values": buffer.values,
        "advantages": buffer.advantages, "returns": buffer.returns,
        "episode_starts": buffer.episode_starts,
    }
    for i, (w, start, end) in enumerate(sequences):
        length = end - start
        for key, src in sources.items():
            out[key][:length, i] = src[start:end, w]
        out["mask"][:length, i] = 1.0
    return {key: torch.as_tensor(value, device=device) for key, value in out.items()}


def select_initial_hidden(
    buffer: RecurrentRolloutBuffer, sequences: Sequence[Tuple[int, int, int]], device: torch.device,
) -> torch.Tensor:
    """[Dòng 13] Hidden đầu mỗi chuỗi lấy từ buffer; bằng 0 nếu chuỗi bắt đầu một episode.

    Trả tensor (4, n_layers, N_seq, H).
    """
    hidden = np.stack([buffer.hiddens[start, :, :, w, :] for w, start, _ in sequences], axis=2)
    keep = np.array(
        [1.0 - buffer.episode_starts[start, w] for w, start, _ in sequences], np.float32
    ).reshape(1, 1, -1, 1)
    return torch.as_tensor(hidden * keep, device=device)


# ============================================================================
# Agent
# ============================================================================


class RecurrentPPOAgent:
    """Bộ điều khiển Recurrent PPO; predict trả hành động LIÊN TỤC giống SAC/PPO."""

    def __init__(self, config: Optional[RecurrentPPOConfig] = None, seed: int = 0, device: str = "cpu"):
        if isinstance(config, dict):
            config = RecurrentPPOConfig(**config)
        self.config = config or RecurrentPPOConfig()
        self.seed = int(seed)
        self.device = torch.device(device)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.policy = RecurrentActorCritic(self.config).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.config.learning_rate)
        self.buffer = RecurrentRolloutBuffer(self.config)
        # Hidden đang chạy của W worker khi huấn luyện (giữ xuyên các iteration).
        self.train_hidden = self.policy.initial_hidden(self.config.n_envs, self.device)
        # Hidden RIÊNG cho suy luận/đánh giá: validate giữa chừng không làm hỏng train_hidden.
        self.eval_hidden: Optional[torch.Tensor] = None
        self.num_timesteps = 0
        self._episode_returns = np.zeros(self.config.n_envs, np.float64)  # tổng thưởng episode đang chạy

    # ========================================================================
    # [Dòng 2-4] Thu thập T bước trên W worker bằng π_θold
    # ========================================================================

    def collect_rollouts(
        self, envs: Sequence[Any], observations: np.ndarray, episode_starts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """[Dòng 2-4] Chạy π_θold trong W môi trường, mỗi môi trường T bước.

        observations (W, D) và episode_starts (W,) là trạng thái hiện tại của các worker.
        Trả (observations, episode_starts) sau bước T để iteration sau dùng tiếp, cùng thống kê.
        """
        c = self.config
        if len(envs) != c.n_envs:
            raise ValueError(f"Cần đúng {c.n_envs} môi trường, nhận {len(envs)}.")
        buffer = self.buffer
        buffer.reset()
        self.policy.eval()
        obs = np.asarray(observations, np.float32).copy()
        starts = np.asarray(episode_starts, np.float32).copy()
        finished_returns: List[float] = []

        # [Dòng 2] for worker = 1..W — W worker chạy đồng bộ, mỗi vòng t là một bước của cả W
        for t in range(c.n_steps):  # [Dòng 3] ... for T timesteps
            hidden_before = self.train_hidden
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, device=self.device)
                starts_t = torch.as_tensor(starts, device=self.device)
                dist, value, new_hidden = self.policy.step(obs_t, hidden_before, starts_t)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(-1)
            action_np = action.cpu().numpy()
            env_actions = np.clip(action_np, -1.0, 1.0)

            next_obs = np.zeros_like(obs)
            next_starts = np.zeros(c.n_envs, np.float32)
            rewards = np.zeros(c.n_envs, np.float32)
            for w, env in enumerate(envs):
                o, r, terminated, truncated, _ = env.step(env_actions[w])
                rewards[w] = float(r)
                self._episode_returns[w] += float(r)
                if terminated or truncated:
                    if truncated and not terminated:
                        # Hết ngày (cắt theo thời gian): o là quan sát 00:00 ngày kế (ScenarioWrapper)
                        # -> dùng để bootstrap; terminated thật thì không bootstrap.
                        buffer.truncated[t, w] = 1.0
                        buffer.bootstrap_observations[t, w] = o
                    finished_returns.append(float(self._episode_returns[w]))
                    self._episode_returns[w] = 0.0
                    o, _ = env.reset()
                    next_starts[w] = 1.0
                next_obs[w] = o

            buffer.add(
                obs, action_np, rewards, starts, value.cpu().numpy(), log_prob.cpu().numpy(),
                hidden_before.cpu().numpy(),
            )
            if buffer.truncated[t].any():
                # V(o_final) với hidden SAU bước t (chưa reset vì o_final vẫn thuộc episode cũ).
                with torch.no_grad():
                    _, boot_value, _, _ = self.policy.forward_sequence(
                        torch.as_tensor(buffer.bootstrap_observations[t], device=self.device).unsqueeze(0),
                        new_hidden,
                        torch.zeros(1, c.n_envs, device=self.device),
                    )
                buffer.bootstrap_values[t] = boot_value[0].cpu().numpy() * buffer.truncated[t]
            self.train_hidden = new_hidden
            obs, starts = next_obs, next_starts
        # [Dòng 4] end for

        buffer.last_observations[:] = obs
        buffer.last_episode_starts[:] = starts
        buffer.final_hidden[:] = self.train_hidden.cpu().numpy()
        buffer.last_values[:] = self._values_of(obs, self.train_hidden, starts)
        self.num_timesteps += c.n_steps * c.n_envs
        stats = {
            "rollout_episodes": float(len(finished_returns)),
            "rollout_reward_mean": float(np.mean(finished_returns)) if finished_returns else float("nan"),
        }
        return obs, starts, stats

    def _values_of(self, obs: np.ndarray, hidden: torch.Tensor, starts: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            _, value, _, _ = self.policy.forward_sequence(
                torch.as_tensor(obs, device=self.device).unsqueeze(0), hidden,
                torch.as_tensor(starts, device=self.device).unsqueeze(0),
            )
        return value[0].cpu().numpy()

    # ========================================================================
    # [Dòng 5-21] Huấn luyện trên rollout vừa thu
    # ========================================================================

    def _prepare_sequences(self):
        """[Dòng 6-13] Tách chuỗi, đệm 0, chọn hidden đầu chuỗi."""
        sequences = build_sequences(self.buffer.episode_starts, self.config.sequence_length)  # [Dòng 6-11]
        batch = pad_sequences(self.buffer, sequences, self.device)  # [Dòng 12]
        hidden0 = select_initial_hidden(self.buffer, sequences, self.device)  # [Dòng 13]
        return sequences, batch, hidden0

    def _minibatches(self, sequences: Sequence[Tuple[int, int, int]]) -> List[np.ndarray]:
        """[Dòng 15] Trộn chỉ số chuỗi; mỗi minibatch gồm số chuỗi sao cho tổng ~batch_size bước."""
        n = len(sequences)
        mean_len = sum(end - start for _, start, end in sequences) / n
        per_batch = max(1, int(round(self.config.batch_size / mean_len)))
        order = self.rng.permutation(n)
        return [order[i:i + per_batch] for i in range(0, n, per_batch)]

    def masked_loss(
        self, batch: Dict[str, torch.Tensor], hidden0: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """[Dòng 16] L^mask(θ): mọi trung bình chỉ lấy trên bước thật (mask = 1).

        L = -E_mask[min(ρ Â, clip(ρ, 1-ε, 1+ε) Â)] + c_v E_mask[(V_θ - R)²] - c_e E_mask[H(π_θ)]
        """
        c = self.config
        mask = batch["mask"]
        n = mask.sum().clamp_min(1.0)

        def masked_mean(x: torch.Tensor) -> torch.Tensor:
            return (x * mask).sum() / n

        log_prob, entropy, values = self.policy.evaluate_actions(
            batch["observations"], batch["actions"], hidden0, batch["episode_starts"]
        )
        advantages = batch["advantages"]
        if c.normalize_advantage:
            adv_mean = masked_mean(advantages)
            adv_std = torch.sqrt(masked_mean((advantages - adv_mean) ** 2))
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)
        # Bước đệm có thể cho log-ratio tuỳ ý: nhân mask trước exp để tránh tràn số.
        log_ratio = (log_prob - batch["old_log_probs"]) * mask
        ratio = torch.exp(log_ratio)
        surrogate = torch.min(
            ratio * advantages,
            torch.clamp(ratio, 1.0 - c.clip_range, 1.0 + c.clip_range) * advantages,
        )
        policy_loss = -masked_mean(surrogate)
        value_loss = masked_mean((batch["returns"] - values) ** 2)
        entropy_mean = masked_mean(entropy)
        loss = policy_loss + c.vf_coef * value_loss - c.ent_coef * entropy_mean
        with torch.no_grad():
            approx_kl = masked_mean((ratio - 1.0) - log_ratio)
            clip_fraction = masked_mean(((ratio - 1.0).abs() > c.clip_range).float())
        stats = {
            "policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
            "entropy": entropy_mean.item(), "approx_kl": approx_kl.item(),
            "clip_fraction": clip_fraction.item(),
        }
        return loss, stats

    def recompute_rollout(self) -> None:
        """[Dòng 19] Recompute hidden states and advantages w.r.t. θ hiện tại.

        Chạy lại θ trên toàn rollout theo thời gian (mỗi worker một chuỗi dài T, bắt đầu từ
        hidden lưu ở t = 0, reset tại episode_start), ghi đè hidden/value/bootstrap value
        trong buffer rồi tính lại GAE (Dòng 5). Sau đó cần gọi lại Dòng 6-13.
        """
        buffer = self.buffer
        with torch.no_grad():
            obs = torch.as_tensor(buffer.observations, device=self.device)
            starts = torch.as_tensor(buffer.episode_starts, device=self.device)
            hidden0 = torch.as_tensor(buffer.hiddens[0], device=self.device)
            _, values, hiddens_before, final_hidden = self.policy.forward_sequence(obs, hidden0, starts)
            buffer.hiddens[:] = hiddens_before.cpu().numpy()
            buffer.values[:] = values.cpu().numpy()
            buffer.final_hidden[:] = final_hidden.cpu().numpy()
            buffer.last_values[:] = self._values_of(
                buffer.last_observations, final_hidden, buffer.last_episode_starts
            )
            if buffer.truncated.any():
                # Hidden SAU bước t = hidden TRƯỚC bước t+1 (chưa reset), hoặc hidden cuối nếu t = T-1.
                after = torch.cat((hiddens_before[1:], final_hidden.unsqueeze(0)), dim=0)
                T, W = buffer.truncated.shape
                after_flat = after.permute(1, 2, 0, 3, 4).reshape(
                    4, self.config.n_lstm_layers, T * W, self.config.lstm_hidden_size
                )
                boot_obs = torch.as_tensor(buffer.bootstrap_observations, device=self.device)
                _, boot_values, _, _ = self.policy.forward_sequence(
                    boot_obs.reshape(1, T * W, -1), after_flat,
                    torch.zeros(1, T * W, device=self.device),
                )
                buffer.bootstrap_values[:] = boot_values.reshape(T, W).cpu().numpy() * buffer.truncated
        buffer.compute_returns_and_advantages()  # [Dòng 5] tính lại Â

    def _current_log_probs(self, batch: Dict[str, torch.Tensor], hidden0: torch.Tensor) -> torch.Tensor:
        """log π_θ(a_t | ...) cho mọi bước của các chuỗi, tính giống hệt lúc tối ưu L^mask."""
        with torch.no_grad():
            log_prob, _, _ = self.policy.evaluate_actions(
                batch["observations"], batch["actions"], hidden0, batch["episode_starts"]
            )
        return log_prob * batch["mask"]

    def train_on_rollout(self) -> Dict[str, float]:
        """[Dòng 5-21] Một iteration huấn luyện trên rollout trong buffer."""
        c = self.config
        if not self.buffer.full:
            raise RuntimeError("Buffer chưa đủ T bước; hãy gọi collect_rollouts trước.")
        self.buffer.compute_returns_and_advantages()  # [Dòng 5]
        sequences, batch, hidden0 = self._prepare_sequences()  # [Dòng 6-13]
        self.policy.train()
        history: List[Dict[str, float]] = []
        epochs_run = 0
        stop = False

        for epoch in range(c.n_epochs):  # [Dòng 14]
            for indices in self._minibatches(sequences):  # [Dòng 15]
                idx = torch.as_tensor(indices, device=self.device, dtype=torch.long)
                mb = {key: value[:, idx] for key, value in batch.items()}
                # [Dòng 16] Optimize L^mask(θ)
                loss, stats = self.masked_loss(mb, hidden0[:, :, idx])
                if not np.isfinite(loss.item()):
                    raise FloatingPointError(f"Recurrent PPO gặp loss không hữu hạn: {stats}")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.optimizer.step()
                history.append(stats)
                if c.target_kl is not None and stats["approx_kl"] > 1.5 * c.target_kl:
                    stop = True  # dừng sớm theo KL (tuỳ chọn, ngoài mã giả)
                    break
            epochs_run = epoch + 1
            if stop or epoch == c.n_epochs - 1:
                break  # epoch cuối: Dòng 19/21 không còn ảnh hưởng nên bỏ qua
            # [Dòng 18-20] if epoch > 0: Recompute hidden states and advantages w.r.t. θ
            if epoch > 0 and c.recompute_hidden:
                self.recompute_rollout()
                sequences, batch, hidden0 = self._prepare_sequences()  # lặp lại Dòng 6-13
            # [Dòng 21] θ_old <- θ: log π_old của epoch sau = log π_θ hiện tại
            if c.update_old_policy_each_epoch:
                batch["old_log_probs"] = self._current_log_probs(batch, hidden0)

        self.policy.eval()
        values, returns = self.buffer.values.ravel(), self.buffer.returns.ravel()
        var_returns = np.var(returns)
        explained_var = float("nan") if var_returns == 0 else float(1.0 - np.var(returns - values) / var_returns)
        result = {key: float(np.mean([h[key] for h in history])) for key in history[0]}
        result.update({
            "explained_variance": explained_var,
            "std": float(self.policy.log_std.exp().mean().item()),
            "epochs_run": float(epochs_run),
            "n_sequences": float(len(sequences)),
            "learning_rate": float(c.learning_rate),
        })
        return result

    # ========================================================================
    # Ngoài mã giả: suy luận, lưu/nạp mô hình
    # ========================================================================

    def reset_state(self) -> None:
        """Xoá hidden suy luận; protocol.episode gọi hàm này ở đầu mỗi ngày đánh giá."""
        self.eval_hidden = None

    def _observations(self, observation) -> Tuple[torch.Tensor, bool]:
        values = np.asarray(observation, dtype=np.float32)
        if values.ndim not in (1, 2) or values.shape[-1] != self.config.observation_dim:
            raise ValueError("Quan sát phải có dạng (observation_dim,) hoặc (batch, observation_dim).")
        if not np.isfinite(values).all():
            raise ValueError("Quan sát chứa NaN hoặc vô cực.")
        single = values.ndim == 1
        tensor = torch.as_tensor(values, device=self.device)
        return (tensor.unsqueeze(0) if single else tensor), single

    def predict(self, observation, deterministic: bool = True):
        """Trả (action, None) như SB3; một quan sát -> shape (1,), float32.

        Hidden suy luận được giữ giữa các lần gọi trong cùng một ngày; gọi reset_state()
        khi sang episode mới.
        """
        obs, single = self._observations(observation)
        batch = obs.shape[0]
        if self.eval_hidden is None or self.eval_hidden.shape[2] != batch:
            self.eval_hidden = self.policy.initial_hidden(batch, self.device)
        with torch.no_grad():
            dist, _, self.eval_hidden = self.policy.step(
                obs, self.eval_hidden, torch.zeros(batch, device=self.device)
            )
            action = dist.mean if deterministic else dist.sample()
        actions = action.cpu().numpy().astype(np.float32)
        if self.config.clip_action_eval:
            actions = np.clip(actions, -1.0, 1.0)
        return (actions[0] if single else actions), None

    def save(self, path) -> None:
        """Lưu mạng và optimizer (không lưu buffer/trạng thái môi trường: không phải resume đầy đủ)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": asdict(self.config), "seed": self.seed,
            "policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(),
            "num_timesteps": self.num_timesteps,
        }, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "RecurrentPPOAgent":
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(RecurrentPPOConfig(**checkpoint["config"]), checkpoint["seed"], device)
        agent.policy.load_state_dict(checkpoint["policy"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.num_timesteps = int(checkpoint["num_timesteps"])
        return agent
