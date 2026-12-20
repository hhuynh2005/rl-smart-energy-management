"""Recurrent PPO using Truncated BPTT, viết bằng PyTorch — phần việc của Lý Đình Sơn.

Mã giả: docs/SON-ma-gia-PPO.jpg (Algorithm 1). Các dòng mã giả được đánh số 1-23 từ trên xuống.

CÁCH ĐỌC FILE
  PHẦN 1. THUẬT TOÁN  RecurrentPPOAgent.learn() chứa đủ 23 dòng mã giả, theo đúng thứ tự.
                      Mỗi bước gọi một hàm; các hàm đó nằm ngay bên dưới, cũng theo thứ tự này.
  PHẦN 2. PHỤ TRỢ     Suy luận và lưu/nạp, cấu hình, mạng LSTM actor-critic, bộ nhớ rollout.

KÝ HIỆU (mã giả -> code)
  W, T      số worker, số bước mỗi worker        -> config.n_envs, config.n_steps
  M         kích thước minibatch, tính theo bước -> config.batch_size
  θ         mạng đang được tối ưu                -> self.policy
  θ_old     mạng dùng để thu thập dữ liệu        -> self.policy_old
  Â         advantage                            -> buffer.advantages
  mask      1 = bước thật, 0 = bước đệm          -> batch["mask"]

KÍCH THƯỚC TENSOR
  Chuỗi:   (L, N, ...)  L = số bước của chuỗi, N = số chuỗi.
  Hidden:  (4, N, H)    4 phần là h và c của LSTM actor, rồi h và c của LSTM critic.

GHI CHÚ
  - Code đếm từ 0: t = 0..T-1, và epoch = 0 là epoch đầu tiên.
  - Một episode là một ngày (96 bước). Hết ngày là hết episode: advantage không cộng giá trị
    của ngày sau, và LSTM bắt đầu ngày mới với hidden = 0.
  - Dòng 21 nằm TRONG vòng epoch, nên θ_old đổi sau mỗi epoch. PPO chuẩn giữ θ_old cố định
    cho đến hết iteration.
  - Code chỉ làm những gì mã giả nêu: không chuẩn hoá advantage, không cắt gradient,
    không dừng sớm theo KL.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.utils.rnn import pad_sequence

# Một đoạn liên tiếp trong rollout: (worker, bước đầu, bước cuối + 1).
Segment = Tuple[int, int, int]


# ============================================================================
# PHẦN 1. THUẬT TOÁN
# ============================================================================


class RecurrentPPOAgent:
    """Algorithm 1 — Recurrent PPO using Truncated BPTT."""

    def __init__(self, config: Optional[RecurrentPPOConfig] = None, seed: int = 0, device: str = "cpu"):
        self.config = config or RecurrentPPOConfig()
        self.seed = int(seed)
        self.device = torch.device(device)
        torch.manual_seed(self.seed)

        self.policy = RecurrentActorCritic(self.config).to(self.device)        # θ
        self.policy_old = deepcopy(self.policy).requires_grad_(False)          # θ_old = θ, không học
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.config.learning_rate)

        self.buffer = RolloutBuffer(self.config, self.device)
        self.worker_state: List[Tuple[Any, bool, torch.Tensor]] = []  # chỗ mỗi worker đang dừng
        self.eval_hidden: Optional[torch.Tensor] = None               # hidden riêng cho predict()
        self.num_timesteps = 0

    # ------------------------------------------------------------------------
    # Toàn bộ mã giả
    # ------------------------------------------------------------------------

    def learn(
        self,
        envs: Sequence[Any],
        total_timesteps: int,
        on_iteration_end: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ) -> None:
        """Dòng 1-23 của mã giả. `on_iteration_end(iteration, stats)` dùng để ghi log và validate."""
        W, T = self.config.n_envs, self.config.n_steps
        n_iterations = ceil(total_timesteps / (W * T))
        self.start_workers(envs)

        # [Dòng 1] for iteration = 1, 2, ... do
        for iteration in range(1, n_iterations + 1):

            # [Dòng 2] for worker = 1, 2, ..., W do
            for worker in range(W):
                # [Dòng 3] Run policy π_θold in environment for T timesteps
                self.run_old_policy(envs[worker], worker)
            # [Dòng 4] end for

            # [Dòng 5] Compute advantage estimates Â_{1,1}, ..., Â_{T,W}
            self.compute_advantages()

            # [Dòng 6] Split trajectories into episodes
            episodes = self.split_into_episodes()

            # [Dòng 7] if fixed sequence length then
            if self.config.sequence_length is not None:
                # [Dòng 8] Split episodes into sequences of fixed length
                sequences = self.split_into_fixed_length(episodes)
            # [Dòng 9] else
            else:
                # [Dòng 10] sequences = episodes
                sequences = episodes
            # [Dòng 11] end if

            # [Dòng 12] Zero pad sequences that are too short
            batch = self.zero_pad(sequences)

            # [Dòng 13] Select initial hidden states of each sequence
            initial_hidden = self.select_initial_hidden(sequences)

            losses: List[Dict[str, float]] = []
            # [Dòng 14] for epoch do
            for epoch in range(self.config.n_epochs):

                # [Dòng 15] for minibatch = 1, 2, ..., MB with size M <= WT do
                for minibatch, minibatch_hidden in self.minibatches(batch, initial_hidden):
                    # [Dòng 16] Optimize L^mask(θ)
                    losses.append(self.optimize_masked_loss(minibatch, minibatch_hidden))
                # [Dòng 17] end for

                # [Dòng 18] if epoch > 0 then
                if epoch > 0:
                    # [Dòng 19] Recompute hidden states and advantages w.r.t. θ
                    self.recompute_hidden_and_advantages()
                    batch = self.zero_pad(sequences)
                    initial_hidden = self.select_initial_hidden(sequences)
                # [Dòng 20] end if

                # [Dòng 21] θ_old <- θ
                self.update_old_policy()
            # [Dòng 22] end for

            # Ngoài mã giả: đếm bước và báo số liệu ra ngoài.
            self.num_timesteps += W * T
            if on_iteration_end is not None:
                on_iteration_end(iteration, self.summarize(losses, episodes))
        # [Dòng 23] end for

    # ------------------------------------------------------------------------
    # [Dòng 2-4] Thu thập dữ liệu bằng π_θold
    # ------------------------------------------------------------------------

    def start_workers(self, envs: Sequence[Any]) -> None:
        """Đưa W môi trường về đầu ngày, mỗi worker một seed riêng."""
        if len(envs) != self.config.n_envs:
            raise ValueError(f"Cần đúng {self.config.n_envs} môi trường, nhận {len(envs)}.")
        self.worker_state = []
        for worker, env in enumerate(envs):
            observation, _ = env.reset(seed=self.seed + worker)
            self.worker_state.append((observation, True, self.zero_hidden()))

    def run_old_policy(self, env: Any, worker: int) -> None:
        """[Dòng 3] Một worker chạy π_θold trong T bước, đi tiếp từ chỗ iteration trước dừng lại."""
        T = self.config.n_steps
        observation, new_episode, hidden = self.worker_state[worker]

        for t in range(T):
            pi_old, hidden = self.read_observation(t, worker, observation, new_episode, hidden)
            action = pi_old.sample()[0, 0]  # a_t ~ π_θold(. | o_1, ..., o_t)

            env_action = action.clamp(-1.0, 1.0).cpu().numpy()
            observation, reward, terminated, truncated, _ = env.step(env_action)
            new_episode = bool(terminated or truncated)
            if new_episode:
                observation, _ = env.reset()

            self.buffer.actions[t, worker] = action
            self.buffer.rewards[t, worker] = float(reward)

        # Ô thứ T nằm ngay sau rollout: Dòng 5 cần V của nó khi ngày vẫn đang chạy dở.
        self.read_observation(T, worker, observation, new_episode, hidden)
        self.worker_state[worker] = (observation, new_episode, hidden)

    def read_observation(
        self, t: int, worker: int, observation: Any, new_episode: bool, hidden: torch.Tensor,
    ) -> Tuple[Normal, torch.Tensor]:
        """Cho mạng θ_old đọc o_t; lưu o_t, hidden và V(o_t) vào ô t. Trả π_θold và hidden kế tiếp."""
        if new_episode:
            hidden = self.zero_hidden()  # ngày mới: LSTM quên ngày cũ
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        pi_old, value, next_hidden = self.policy_old(observation.view(1, 1, -1), hidden)

        self.buffer.observations[t, worker] = observation
        self.buffer.new_episode[t, worker] = float(new_episode)
        self.buffer.hiddens[t, :, worker] = hidden[:, 0]
        self.buffer.values[t, worker] = value[0, 0]
        return pi_old, next_hidden

    # ------------------------------------------------------------------------
    # [Dòng 5] Advantage
    # ------------------------------------------------------------------------

    def compute_advantages(self) -> None:
        """[Dòng 5] Tính Â bằng GAE, đi ngược từ bước cuối về bước đầu, cho cả W worker:

            δ_t = r_t + γ V(o_{t+1}) - V(o_t)
            Â_t = δ_t + γ λ Â_{t+1}
            R_t = Â_t + V(o_t)              (mục tiêu học của critic)

        Nếu bước t+1 đã sang ngày mới thì V(o_{t+1}) và Â_{t+1} được tính là 0.
        """
        buffer, gamma, lam = self.buffer, self.config.gamma, self.config.gae_lambda
        advantage = torch.zeros(self.config.n_envs, device=self.device)
        for t in reversed(range(self.config.n_steps)):
            same_episode = 1.0 - buffer.new_episode[t + 1]
            delta = buffer.rewards[t] + gamma * same_episode * buffer.values[t + 1] - buffer.values[t]
            advantage = delta + gamma * lam * same_episode * advantage
            buffer.advantages[t] = advantage
            buffer.returns[t] = advantage + buffer.values[t]

    # ------------------------------------------------------------------------
    # [Dòng 6-13] Từ quỹ đạo thành các chuỗi để huấn luyện LSTM
    # ------------------------------------------------------------------------

    def split_into_episodes(self) -> List[Segment]:
        """[Dòng 6] Cắt quỹ đạo T bước của từng worker tại các bước bắt đầu ngày mới."""
        T = self.config.n_steps
        episodes: List[Segment] = []
        for worker in range(self.config.n_envs):
            starts = [0] + [t for t in range(1, T) if self.buffer.new_episode[t, worker] == 1.0]
            ends = starts[1:] + [T]
            episodes += [(worker, start, end) for start, end in zip(starts, ends)]
        return episodes

    def split_into_fixed_length(self, episodes: List[Segment]) -> List[Segment]:
        """[Dòng 8] Cắt mỗi episode thành các chuỗi dài `sequence_length`; chuỗi cuối có thể ngắn hơn.

        Đây là chỗ "truncated" của Truncated BPTT: gradient không lan qua ranh giới hai chuỗi.
        """
        length = self.config.sequence_length
        return [
            (worker, first, min(first + length, end))
            for worker, start, end in episodes
            for first in range(start, end, length)
        ]

    def zero_pad(self, sequences: List[Segment]) -> Dict[str, torch.Tensor]:
        """[Dòng 12] Xếp các chuỗi thành tensor (L, N, ...), chuỗi ngắn được thêm 0 vào cuối."""
        buffer = self.buffer

        def pad(data: torch.Tensor) -> torch.Tensor:
            return pad_sequence([data[start:end, worker] for worker, start, end in sequences])

        return {
            "observations": pad(buffer.observations),
            "actions": pad(buffer.actions),
            "advantages": pad(buffer.advantages),
            "returns": pad(buffer.returns),
            "mask": pad(torch.ones_like(buffer.rewards)),  # bước thật = 1, phần đệm = 0
        }

    def select_initial_hidden(self, sequences: List[Segment]) -> torch.Tensor:
        """[Dòng 13] Lấy hidden đã lưu tại bước đầu mỗi chuỗi (bằng 0 nếu đó là đầu ngày)."""
        return torch.stack(
            [self.buffer.hiddens[start, :, worker] for worker, start, _ in sequences], dim=1
        )

    # ------------------------------------------------------------------------
    # [Dòng 15-16] Tối ưu L^mask(θ)
    # ------------------------------------------------------------------------

    def minibatches(
        self, batch: Dict[str, torch.Tensor], initial_hidden: torch.Tensor,
    ) -> Iterator[Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
        """[Dòng 15] Trộn thứ tự các CHUỖI rồi chia nhóm, mỗi nhóm khoảng M bước.

        Các bước bên trong một chuỗi giữ nguyên thứ tự thời gian để LSTM học được.
        """
        length, n_sequences = batch["mask"].shape
        sequences_per_minibatch = max(1, self.config.batch_size // length)
        order = torch.randperm(n_sequences, device=self.device)
        for chosen in order.split(sequences_per_minibatch):
            yield {name: data[:, chosen] for name, data in batch.items()}, initial_hidden[:, chosen]

    def optimize_masked_loss(
        self, minibatch: Dict[str, torch.Tensor], initial_hidden: torch.Tensor,
    ) -> Dict[str, float]:
        """[Dòng 16] Một bước Adam để tăng L^mask(θ)."""
        objective, stats = self.masked_objective(minibatch, initial_hidden)
        loss = -objective  # Adam tìm cực tiểu, nên đổi dấu để L^mask tăng
        self.optimizer.zero_grad()
        loss.backward()    # BPTT: gradient đi ngược qua các bước của từng chuỗi
        self.optimizer.step()
        return stats

    def masked_objective(
        self, minibatch: Dict[str, torch.Tensor], initial_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """[Dòng 16] L^mask(θ) = E_mask[ L_clip - c_v (V_θ - R)² + c_e H(π_θ) ], trong đó

            ratio  = π_θ(a|o) / π_θold(a|o)
            L_clip = min( ratio Â, clip(ratio, 1-ε, 1+ε) Â )
            E_mask = trung bình chỉ trên các bước thật (mask = 1)
        """
        c = self.config
        observations, actions = minibatch["observations"], minibatch["actions"]
        advantages, returns, mask = minibatch["advantages"], minibatch["returns"], minibatch["mask"]

        def masked_mean(x: torch.Tensor) -> torch.Tensor:
            return (x * mask).sum() / mask.sum()

        pi, values, _ = self.policy(observations, initial_hidden)
        pi_old, _, _ = self.policy_old(observations, initial_hidden)

        log_ratio = (pi.log_prob(actions) - pi_old.log_prob(actions)).sum(-1)
        ratio = torch.exp(log_ratio * mask)  # ở bước đệm ratio = 1, tránh tràn số
        clipped_ratio = ratio.clamp(1.0 - c.clip_range, 1.0 + c.clip_range)

        clip_objective = masked_mean(torch.min(ratio * advantages, clipped_ratio * advantages))
        value_loss = masked_mean((values - returns) ** 2)
        entropy = masked_mean(pi.entropy().sum(-1))
        objective = clip_objective - c.vf_coef * value_loss + c.ent_coef * entropy

        stats = {
            "policy_loss": -clip_objective.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }
        return objective, stats

    # ------------------------------------------------------------------------
    # [Dòng 18-21] Làm mới dữ liệu sau mỗi epoch
    # ------------------------------------------------------------------------

    @torch.no_grad()
    def recompute_hidden_and_advantages(self) -> None:
        """[Dòng 19] θ đã đổi nên hidden, V và Â đã lưu bị cũ: cho θ đọc lại rollout từ đầu đến cuối.

        Quan sát, hành động và phần thưởng giữ nguyên, không chạy lại môi trường.
        """
        buffer = self.buffer
        hidden = buffer.hiddens[0]
        for t in range(self.config.n_steps + 1):
            same_episode = 1.0 - buffer.new_episode[t]
            hidden = hidden * same_episode.view(1, -1, 1)  # ngày mới: hidden = 0
            buffer.hiddens[t] = hidden
            _, value, hidden = self.policy(buffer.observations[t:t + 1], hidden)
            buffer.values[t] = value[0]
        self.compute_advantages()

    def update_old_policy(self) -> None:
        """[Dòng 21] θ_old <- θ: chép toàn bộ trọng số."""
        self.policy_old.load_state_dict(self.policy.state_dict())

    # ========================================================================
    # PHẦN 2. PHỤ TRỢ (ngoài mã giả)
    # ========================================================================

    def zero_hidden(self) -> torch.Tensor:
        """Hidden lúc đầu ngày cho một môi trường, dạng (4, 1, H)."""
        return torch.zeros(4, 1, self.config.lstm_hidden_size, device=self.device)

    def summarize(self, losses: List[Dict[str, float]], episodes: List[Segment]) -> Dict[str, float]:
        """Số liệu của một iteration để ghi log."""
        stats = {name: float(np.mean([loss[name] for loss in losses])) for name in losses[0]}
        stats["rollout_reward_mean"] = self.buffer.rewards.sum().item() / len(episodes)
        stats["std"] = self.policy.log_std.exp().mean().item()
        return stats

    # ---- Suy luận: protocol.py gọi reset_state() đầu mỗi ngày, rồi predict() từng bước ----

    def reset_state(self) -> None:
        """Xoá hidden suy luận khi sang ngày mới."""
        self.eval_hidden = None

    @torch.no_grad()
    def predict(self, observation: Any, deterministic: bool = True) -> Tuple[np.ndarray, None]:
        """Nhận một quan sát (observation_dim,), trả (hành động trong [-1, 1], None) như SB3."""
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (self.config.observation_dim,):
            raise ValueError(f"Quan sát phải có dạng ({self.config.observation_dim},).")
        if not np.isfinite(observation).all():
            raise ValueError("Quan sát chứa NaN hoặc vô cực.")
        if self.eval_hidden is None:
            self.eval_hidden = self.zero_hidden()

        observation = torch.as_tensor(observation, device=self.device).view(1, 1, -1)
        pi, _, self.eval_hidden = self.policy(observation, self.eval_hidden)
        action = pi.mean if deterministic else pi.sample()
        return action[0, 0].clamp(-1.0, 1.0).cpu().numpy(), None

    # ---- Lưu và nạp mô hình ----

    def save(self, path: Any) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.config.to_dict(),
            "seed": self.seed,
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "num_timesteps": self.num_timesteps,
        }, path)

    @classmethod
    def load(cls, path: Any, device: str = "cpu") -> RecurrentPPOAgent:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(RecurrentPPOConfig(**checkpoint["config"]), checkpoint["seed"], device)
        agent.policy.load_state_dict(checkpoint["policy"])
        agent.update_old_policy()
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.num_timesteps = int(checkpoint["num_timesteps"])
        return agent


@dataclass
class RecurrentPPOConfig:
    """Siêu tham số của Recurrent PPO."""

    algorithm: str = "recurrent_ppo"
    observation_dim: int = 7
    action_dim: int = 1
    # Mạng
    lstm_hidden_size: int = 64
    mlp_hidden: List[int] = field(default_factory=lambda: [64])
    log_std_init: float = 0.0
    # Thu thập dữ liệu
    n_envs: int = 4                        # [Dòng 2] W
    n_steps: int = 480                     # [Dòng 3] T = 5 ngày x 96 bước
    gamma: float = 0.99                    # [Dòng 5] γ
    gae_lambda: float = 0.95               # [Dòng 5] λ
    # Truncated BPTT
    sequence_length: Optional[int] = 32    # [Dòng 7-10] 32 bước = 8 giờ; None: sequences = episodes
    # Tối ưu
    n_epochs: int = 10                     # [Dòng 14]
    batch_size: int = 384                  # [Dòng 15] M <= W * T, đơn vị là bước
    learning_rate: float = 3e-4            # [Dòng 16]
    clip_range: float = 0.2                # [Dòng 16] ε
    vf_coef: float = 0.5                   # [Dòng 16] c_v
    ent_coef: float = 0.005                # [Dòng 16] c_e

    def __post_init__(self) -> None:
        sizes = (
            self.observation_dim, self.action_dim, self.lstm_hidden_size, *self.mlp_hidden,
            self.n_envs, self.n_steps, self.n_epochs, self.batch_size,
        )
        if min(sizes) < 1:
            raise ValueError("Các tham số kích thước và số bước phải dương.")
        if self.batch_size > self.n_envs * self.n_steps:
            raise ValueError("Cần batch_size <= n_envs * n_steps (M <= WT).")
        if self.sequence_length is not None and self.sequence_length < 1:
            raise ValueError("sequence_length phải là None hoặc số nguyên >= 1.")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma và gae_lambda phải nằm trong [0, 1].")
        if self.learning_rate <= 0 or self.clip_range <= 0:
            raise ValueError("learning_rate và clip_range phải dương.")
        if self.vf_coef < 0 or self.ent_coef < 0:
            raise ValueError("vf_coef và ent_coef không được âm.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RecurrentActorCritic(nn.Module):
    """Mạng của θ và θ_old, gồm hai nhánh tách riêng:

        actor :  o_t -> LSTM -> MLP -> μ_t,   π(a | o_1..o_t) = Normal(μ_t, σ)
        critic:  o_t -> LSTM -> MLP -> V(o_1..o_t)
    """

    def __init__(self, config: RecurrentPPOConfig):
        super().__init__()
        H = config.lstm_hidden_size
        self.actor_lstm = nn.LSTM(config.observation_dim, H)
        self.actor_mlp = make_mlp([H, *config.mlp_hidden, config.action_dim])
        self.log_std = nn.Parameter(torch.full((config.action_dim,), float(config.log_std_init)))
        self.critic_lstm = nn.LSTM(config.observation_dim, H)
        self.critic_mlp = make_mlp([H, *config.mlp_hidden, 1])

    def forward(
        self, observations: torch.Tensor, hidden: torch.Tensor,
    ) -> Tuple[Normal, torch.Tensor, torch.Tensor]:
        """Đọc N chuỗi dài L bước: observations (L, N, obs_dim), hidden đầu chuỗi (4, N, H).

        Trả phân phối π và V (L, N) tại mọi bước, cùng hidden sau bước cuối (4, N, H).
        """
        h_actor, c_actor, h_critic, c_critic = hidden.unsqueeze(1)  # mỗi phần (1, N, H)
        actor_out, (h_actor, c_actor) = self.actor_lstm(observations, (h_actor, c_actor))
        critic_out, (h_critic, c_critic) = self.critic_lstm(observations, (h_critic, c_critic))

        pi = Normal(self.actor_mlp(actor_out), self.log_std.exp())
        values = self.critic_mlp(critic_out).squeeze(-1)
        return pi, values, torch.cat((h_actor, c_actor, h_critic, c_critic))


def make_mlp(sizes: List[int]) -> nn.Sequential:
    """Các lớp Linear xen kẽ Tanh; lớp cuối không có Tanh."""
    layers: List[nn.Module] = []
    for size_in, size_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(size_in, size_out), nn.Tanh()]
    return nn.Sequential(*layers[:-1])


class RolloutBuffer:
    """Dữ liệu một iteration; hai trục đầu là (bước t, worker).

    Những gì gắn với quan sát có T+1 ô: ô cuối là trạng thái ngay sau rollout, dùng cho GAE.
    """

    def __init__(self, config: RecurrentPPOConfig, device: torch.device):
        T, W, H = config.n_steps, config.n_envs, config.lstm_hidden_size
        # Ghi ở Dòng 3 (riêng hiddens và values được ghi lại ở Dòng 19)
        self.observations = torch.zeros(T + 1, W, config.observation_dim, device=device)
        self.new_episode = torch.zeros(T + 1, W, device=device)    # 1 = bước đầu của một ngày
        self.hiddens = torch.zeros(T + 1, 4, W, H, device=device)  # hidden TRƯỚC khi đọc o_t
        self.values = torch.zeros(T + 1, W, device=device)         # V(o_t)
        self.actions = torch.zeros(T, W, config.action_dim, device=device)  # trước khi cắt về [-1, 1]
        self.rewards = torch.zeros(T, W, device=device)
        # Ghi ở Dòng 5 (và tính lại ở Dòng 19)
        self.advantages = torch.zeros(T, W, device=device)         # Â_t
        self.returns = torch.zeros(T, W, device=device)            # R_t
