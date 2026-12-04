"""Kiểm thử các chỗ dễ sai của Recurrent PPO (Truncated BPTT) — phần của Lý Đình Sơn.

Chạy: python -m unittest tests.test_recurrent_ppo -v   (hoặc pytest tests/test_recurrent_ppo.py)
Dùng mạng nhỏ và môi trường giả nên chạy nhanh; không đo chất lượng học.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from sems_rl.agents.recurrent_ppo import (
    RecurrentPPOAgent,
    RecurrentPPOConfig,
    RecurrentRolloutBuffer,
    build_sequences,
    pad_sequences,
    select_initial_hidden,
)
from sems_rl.experiments import protocol


def small_config(**overrides):
    values = dict(
        lstm_hidden_size=8, mlp_hidden=[8], n_envs=2, n_steps=12,
        batch_size=8, n_epochs=3,
    )
    values.update(overrides)
    return RecurrentPPOConfig(**values)


class FakeDayEnv(gym.Env):
    """Môi trường giả: quan sát 7 chiều ngẫu nhiên, episode dài `length` bước rồi truncated."""

    observation_space = gym.spaces.Box(0.0, 1.0, (7,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def __init__(self, length=5):
        self.length = length
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.np_random.random(7).astype(np.float32), {}

    def step(self, action):
        self.t += 1
        reward = -float(np.abs(action).sum())
        obs = self.np_random.random(7).astype(np.float32)
        return obs, reward, False, self.t >= self.length, {}


def collect(agent, length=5):
    envs = [FakeDayEnv(length) for _ in range(agent.config.n_envs)]
    obs = np.stack([env.reset(seed=w)[0] for w, env in enumerate(envs)])
    starts = np.ones(agent.config.n_envs, np.float32)
    return agent.collect_rollouts(envs, obs, starts)


class ConfigTests(unittest.TestCase):
    def test_rejects_invalid_values(self):
        for overrides in (
            {"batch_size": 25},          # > n_envs * n_steps = 24
            {"sequence_length": 0},
            {"gamma": 1.5},
            {"activation": "gelu"},
            {"mlp_hidden": [0]},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                small_config(**overrides)

    def test_default_matches_yaml(self):
        import yaml
        path = Path(__file__).resolve().parents[1] / "configs/recurrent_ppo.yaml"
        agent_cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["agent"]
        self.assertEqual(RecurrentPPOConfig(**agent_cfg).to_dict(), RecurrentPPOConfig().to_dict())


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.starts = np.zeros((10, 2), np.float32)
        self.starts[0, :] = 1.0
        self.starts[4, :] = 1.0

    def test_sequences_equal_episodes(self):
        seqs = build_sequences(self.starts, None)
        self.assertEqual(seqs, [(0, 0, 4), (0, 4, 10), (1, 0, 4), (1, 4, 10)])

    def test_fixed_length_sequences_do_not_cross_episodes(self):
        seqs = [s for s in build_sequences(self.starts, 3) if s[0] == 0]
        self.assertEqual(seqs, [(0, 0, 3), (0, 3, 4), (0, 4, 7), (0, 7, 10)])

    def test_episode_cut_by_rollout_start(self):
        starts = np.zeros((6, 1), np.float32)  # rollout bắt đầu giữa episode
        starts[3, 0] = 1.0
        self.assertEqual(build_sequences(starts, None), [(0, 0, 3), (0, 3, 6)])

    def _buffer(self):
        config = small_config(n_envs=2, n_steps=10, batch_size=4)
        buffer = RecurrentRolloutBuffer(config)
        buffer.episode_starts[:] = self.starts
        buffer.observations[:] = np.arange(10 * 2 * 7, dtype=np.float32).reshape(10, 2, 7)
        buffer.hiddens[:] = np.random.default_rng(0).normal(size=buffer.hiddens.shape)
        return buffer

    def test_zero_padding_and_mask(self):
        buffer = self._buffer()
        seqs = build_sequences(buffer.episode_starts, None)
        batch = pad_sequences(buffer, seqs, torch.device("cpu"))
        self.assertEqual(batch["observations"].shape, (6, 4, 7))
        self.assertEqual(batch["mask"].sum(0).tolist(), [4.0, 6.0, 4.0, 6.0])
        # Phần đệm của chuỗi ngắn (dài 4) bằng 0.
        self.assertTrue(torch.all(batch["observations"][4:, 0] == 0))
        np.testing.assert_array_equal(batch["observations"][:4, 0].numpy(), buffer.observations[0:4, 0])

    def test_initial_hidden_zero_at_episode_start(self):
        buffer = self._buffer()
        seqs = build_sequences(buffer.episode_starts, 3)
        hidden0 = select_initial_hidden(buffer, seqs, torch.device("cpu"))
        self.assertEqual(hidden0.shape, (4, 1, len(seqs), 8))
        for i, (w, start, _) in enumerate(seqs):
            if buffer.episode_starts[start, w]:
                self.assertTrue(torch.all(hidden0[:, :, i] == 0))
            else:
                np.testing.assert_allclose(
                    hidden0[:, :, i].numpy(), buffer.hiddens[start, :, :, w, :], rtol=1e-6
                )


class GAETests(unittest.TestCase):
    def test_matches_hand_computation_with_truncation(self):
        config = small_config(n_envs=1, n_steps=3, batch_size=3, gamma=0.9, gae_lambda=0.8)
        buffer = RecurrentRolloutBuffer(config)
        buffer.rewards[:, 0] = [1.0, 2.0, 3.0]
        buffer.values[:, 0] = [0.5, 0.4, 0.3]
        buffer.episode_starts[:, 0] = [1.0, 0.0, 1.0]  # bước 1 hết ngày, bước 2 là ngày mới
        buffer.truncated[1, 0] = 1.0
        buffer.bootstrap_values[1, 0] = 2.0
        buffer.last_values[0] = 0.7
        buffer.last_episode_starts[0] = 0.0
        buffer.compute_returns_and_advantages()

        g, lam = 0.9, 0.8
        d2 = 3.0 + g * 0.7 - 0.3
        a2 = d2
        d1 = (2.0 + g * 2.0) - 0.4  # không bootstrap qua ranh giới, nhưng cộng γ V(o_final)
        a1 = d1
        d0 = 1.0 + g * 0.4 - 0.5
        a0 = d0 + g * lam * a1
        np.testing.assert_allclose(buffer.advantages[:, 0], [a0, a1, a2], rtol=1e-6)
        np.testing.assert_allclose(buffer.returns[:, 0], buffer.advantages[:, 0] + buffer.values[:, 0])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.agent = RecurrentPPOAgent(small_config(), seed=0)

    def test_masked_loss_ignores_padding(self):
        collect(self.agent)
        self.agent.buffer.compute_returns_and_advantages()
        _, batch, hidden0 = self.agent._prepare_sequences()
        loss1, _ = self.agent.masked_loss(batch, hidden0)
        pad = batch["mask"] == 0
        self.assertTrue(pad.any())
        noisy = {k: v.clone() for k, v in batch.items()}
        for key in ("old_log_probs", "advantages", "returns"):
            noisy[key][pad] = 1e3
        noisy["actions"][pad] = 5.0
        noisy["observations"][pad] = 9.0
        loss2, _ = self.agent.masked_loss(noisy, hidden0)
        torch.testing.assert_close(loss1, loss2)

    def test_recompute_changes_hidden_after_weight_change(self):
        collect(self.agent)
        before_hidden = self.agent.buffer.hiddens.copy()
        before_values = self.agent.buffer.values.copy()
        with torch.no_grad():
            for p in self.agent.policy.parameters():
                p.add_(0.1)
        self.agent.recompute_rollout()
        np.testing.assert_array_equal(self.agent.buffer.hiddens[0], before_hidden[0])  # hidden t=0 giữ nguyên
        self.assertFalse(np.allclose(self.agent.buffer.hiddens[1:], before_hidden[1:]))
        self.assertFalse(np.allclose(self.agent.buffer.values, before_values))

    def test_recompute_without_weight_change_is_identity(self):
        collect(self.agent)
        hiddens, values = self.agent.buffer.hiddens.copy(), self.agent.buffer.values.copy()
        self.agent.recompute_rollout()
        np.testing.assert_allclose(self.agent.buffer.hiddens, hiddens, atol=1e-5)
        np.testing.assert_allclose(self.agent.buffer.values, values, atol=1e-5)

    def test_recompute_flag(self):
        for flag, expected in ((True, 1), (False, 0)):  # n_epochs=3: chỉ epoch 1 (epoch 2 là cuối)
            with self.subTest(recompute_hidden=flag):
                agent = RecurrentPPOAgent(small_config(recompute_hidden=flag), seed=0)
                collect(agent)
                with patch.object(agent, "recompute_rollout", wraps=agent.recompute_rollout) as spy:
                    agent.train_on_rollout()
                self.assertEqual(spy.call_count, expected)

    def test_update_old_policy_flag(self):
        for flag, expected in ((True, 2), (False, 0)):  # epoch 0 và 1; epoch cuối bỏ qua
            with self.subTest(update_old_policy_each_epoch=flag):
                agent = RecurrentPPOAgent(small_config(update_old_policy_each_epoch=flag), seed=0)
                collect(agent)
                with patch.object(agent, "_current_log_probs", wraps=agent._current_log_probs) as spy:
                    agent.train_on_rollout()
                self.assertEqual(spy.call_count, expected)

    def test_smoke_collect_and_train(self):
        for seq_len in (None, 2):
            with self.subTest(sequence_length=seq_len):
                agent = RecurrentPPOAgent(small_config(sequence_length=seq_len), seed=1)
                obs, starts, rollout = collect(agent)
                self.assertEqual(obs.shape, (2, 7))
                self.assertEqual(agent.num_timesteps, 24)
                self.assertGreater(rollout["rollout_episodes"], 0)
                self.assertTrue(agent.buffer.truncated.any())
                stats = agent.train_on_rollout()
                for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
                    self.assertTrue(np.isfinite(stats[key]), key)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.agent = RecurrentPPOAgent(small_config(), seed=0)
        self.observations = np.random.default_rng(3).random((5, 7)).astype(np.float32)

    def _run_day(self, agent):
        agent.reset_state()
        return np.stack([agent.predict(o)[0] for o in self.observations])

    def test_predict_shape_range_and_reset(self):
        first = self._run_day(self.agent)
        second = self._run_day(self.agent)
        self.assertEqual(first.shape, (5, 1))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.all(np.abs(first) <= 1.0))
        np.testing.assert_array_equal(first, second)

    def test_hidden_state_carries_within_day(self):
        self.agent.reset_state()
        a1, _ = self.agent.predict(self.observations[0])
        a2, _ = self.agent.predict(self.observations[0])  # cùng quan sát nhưng hidden đã khác
        self.assertFalse(np.allclose(a1, a2))

    def test_rejects_nan(self):
        with self.assertRaises(ValueError):
            self.agent.predict(np.full(7, np.nan, np.float32))

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            self.agent.save(path)
            loaded = RecurrentPPOAgent.load(path)
        np.testing.assert_array_equal(self._run_day(self.agent), self._run_day(loaded))


class _FakeBase:
    delta_t = 0.25
    p_load_max_train = 1.0
    p_pv_rated = 1.0

    def __init__(self):
        self.day_df = pd.DataFrame({"is_weekday": [1] * 3})
        self.current_step = 0


class _FakeProtocolEnv:
    """Đủ thuộc tính để protocol.episode chạy: 3 bước/ngày."""

    def __init__(self):
        self.base = _FakeBase()

    @property
    def unwrapped(self):
        return self.base

    def reset(self, seed=None, options=None):
        self.base.current_step = 0
        return np.zeros(7, np.float32), {}

    def step(self, action):
        self.base.current_step += 1
        done = self.base.current_step >= 3
        return np.zeros(7, np.float32), 0.0, False, done, {"step": self.base.current_step}


class ProtocolIntegrationTests(unittest.TestCase):
    def test_episode_resets_recurrent_state_each_day(self):
        agent = RecurrentPPOAgent(small_config(), seed=0)
        policy = protocol.policy_function(model=agent)
        self.assertTrue(callable(getattr(policy, "reset_state", None)))
        env = _FakeProtocolEnv()
        with patch.object(agent, "reset_state", wraps=agent.reset_state) as spy:
            policy.reset_state = agent.reset_state  # trỏ lại vào spy
            for day in range(2):
                history = protocol.episode(env, policy, day, seed=0, initial_soc=0.5)
                self.assertEqual(len(history), 3)
        self.assertEqual(spy.call_count, 2)

    def test_stateless_policy_unchanged(self):
        policy = protocol.policy_function(baseline="no_battery")
        history = protocol.episode(_FakeProtocolEnv(), policy, 0, seed=0, initial_soc=0.5)
        self.assertEqual(len(history), 3)

    def test_load_policy_from_run_maps_recurrent_ppo(self):
        agent = RecurrentPPOAgent(small_config(), seed=0)
        metadata = {"method": "recurrent_ppo", "backend": "custom",
                    "settings": {"agent": agent.config.to_dict()}}
        with tempfile.TemporaryDirectory() as tmp:
            agent.save(Path(tmp) / "best.pt")
            policy, label = protocol.load_policy_from_run(Path(tmp), metadata)
        self.assertEqual(label, "recurrent_ppo_custom")
        self.assertTrue(callable(getattr(policy, "reset_state", None)))
        action = policy(np.zeros(7, np.float32), {})
        self.assertEqual(action.shape, (1,))
        self.assertEqual(protocol.display_method_name(label), "Recurrent PPO (LSTM)")


if __name__ == "__main__":
    unittest.main()
