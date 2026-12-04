"""Kiểm thử cho thuật toán PPO, DummyVecEnv + ScenarioWrapper và CLI train_ppo.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from sems_rl.agents.ppo import (
    PPOAgent,
    PPOAgentWrapper,
    PPOConfig,
    RolloutBuffer,
    linear_lr_schedule,
    load_ppo_model,
)
from sems_rl.experiments.protocol import (
    ROOT,
    infer_run_identity,
    load_policy_from_run,
    make_env,
    read_settings,
    seed_everything,
)


class PPOModuleTests(unittest.TestCase):
    def test_config_validation_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            PPOConfig(n_envs=2, n_steps=10, batch_size=32)  # batch > rollout
        with self.assertRaises(ValueError):
            PPOConfig(activation="sigmoid")
        with self.assertRaises(ValueError):
            PPOConfig(lr_schedule="cosine")
        with self.assertRaises(ValueError):
            PPOConfig(sde_sample_freq=0)
        with self.assertRaises(ValueError):
            PPOConfig(ent_coef=-0.1)
        with self.assertRaises(ValueError):
            PPOConfig(vf_coef=-0.5)
        with self.assertRaises(ValueError):
            PPOConfig(net_arch={"pi": [64]})
        with self.assertRaises(ValueError):
            PPOConfig(backend="unknown")
        with self.assertRaises(ValueError):
            PPOConfig(backend="custom", use_sde=True)

    def test_linear_schedule_bounds(self):
        sched = linear_lr_schedule(3e-4, min_ratio=0.1)
        self.assertAlmostEqual(sched(1.0), 3e-4)
        self.assertAlmostEqual(sched(0.0), 3e-5)

    def test_dummy_vec_env_terminal_observation_uses_next_day(self):
        settings = read_settings(default_config="configs/ppo.yaml")
        probe = make_env(settings, split="train", scenario="S5")
        pipeline = probe.unwrapped.data_pipeline
        probe.close()

        def _make():
            return make_env(settings, split="train", scenario="S5", data_pipeline=pipeline)

        vec = DummyVecEnv([_make])
        vec.envs[0].reset(seed=0, options={"day_offset": 0, "initial_soc": 0.5})
        infos = None
        for _ in range(96):
            _, _, dones, infos = vec.step(np.array([[0.0]], dtype=np.float32))
        self.assertTrue(bool(dones[0]))
        term_obs = infos[0]["terminal_observation"]
        row_next = pipeline.get_day_data(1, "train").iloc[0]
        expected_load = row_next["p_load_kw"] / pipeline.p_load_max_train
        self.assertAlmostEqual(float(term_obs[0]), 0.5, places=5)
        self.assertAlmostEqual(float(term_obs[1]), float(expected_load), places=5)
        self.assertEqual(infos[0]["continuation"], "next_day_same_split")
        vec.close()

    def test_dummy_vec_env_split_boundary_is_terminal(self):
        settings = read_settings(default_config="configs/ppo.yaml")
        probe = make_env(settings, split="train", scenario="S5")
        pipeline = probe.unwrapped.data_pipeline
        last_train_day = pipeline.get_num_days("train") - 1
        probe.close()

        def _make():
            return make_env(settings, split="train", scenario="S5", data_pipeline=pipeline)

        vec = DummyVecEnv([_make])
        vec.envs[0].reset(seed=0, options={"day_offset": last_train_day, "initial_soc": 0.5})
        infos = None
        dones = None
        for _ in range(96):
            _, _, dones, infos = vec.step(np.array([[0.0]], dtype=np.float32))
        self.assertTrue(bool(dones[0]))
        self.assertEqual(infos[0]["continuation"], "dataset_boundary_terminal")
        self.assertIsNot(infos[0].get("TimeLimit.truncated"), True)
        vec.close()

    def test_ppo_wrapper_clips_actions_and_rejects_nan(self):
        seed_everything(0)
        settings = read_settings(default_config="configs/ppo.yaml")
        env = make_env(settings, split="train", scenario="S5")
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=8,
            n_epochs=1,
            policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}},
            device="cpu",
            verbose=0,
        )
        wrapper = PPOAgentWrapper(model, clip_action=True)
        obs, _ = env.reset(seed=0)
        action, _ = wrapper.predict(obs, deterministic=True)
        self.assertEqual(action.shape, (1,))
        self.assertEqual(action.dtype, np.float32)
        self.assertTrue(-1.0 <= float(action[0]) <= 1.0)
        with self.assertRaises(ValueError):
            wrapper.predict(np.full(7, np.nan, dtype=np.float32))
        env.close()

        class _OutOfBoundsStub:
            def __init__(self, value: float):
                self.value = value

            def predict(self, obs, deterministic=True):
                return np.array([self.value], dtype=np.float32), None

        hi, _ = PPOAgentWrapper(_OutOfBoundsStub(2.5), clip_action=True).predict(np.zeros(7, dtype=np.float32))
        lo, _ = PPOAgentWrapper(_OutOfBoundsStub(-3.2), clip_action=True).predict(np.zeros(7, dtype=np.float32))
        self.assertEqual(float(hi[0]), 1.0)
        self.assertEqual(float(lo[0]), -1.0)

    def test_train_ppo_cli_smoke_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = read_settings(default_config="configs/ppo.yaml")
            settings["agent"].update(
                {
                    "net_arch": {"pi": [16, 16], "vf": [16, 16]},
                    "n_envs": 2,
                    "n_steps": 16,
                    "batch_size": 8,
                    "n_epochs": 2,
                }
            )
            settings["training"].update(
                {
                    "total_timesteps": 64,
                    "eval_freq": 32,
                    "eval_days": 1,
                    "log_freq": 32,
                    "seeds": [0],
                }
            )
            settings.pop("environment")
            cfg_path = root / "ppo.yaml"
            cfg_path.write_text(yaml.safe_dump(settings), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "train_ppo.py",
                    "--config",
                    str(cfg_path),
                    "--device",
                    "cpu",
                    "--output",
                    str(root / "runs"),
                ],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            run_dir = root / "runs/ppo_seed0"
            self.assertTrue((run_dir / "best.zip").is_file())
            self.assertTrue((run_dir / "last.zip").is_file())
            self.assertTrue((run_dir / "training.csv").is_file())
            self.assertTrue((run_dir / "learning_curve.png").is_file())

            summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["test_used_for_selection"])
            self.assertGreaterEqual(summary["total_timesteps"], 64)

            meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["settings"]["environment"]["data"]["file_path"], "data/processed.csv")

            val_df = pd.read_csv(run_dir / "validation.csv")
            self.assertEqual(val_df["step"].tolist(), [0, 32, 64])

            loaded = load_ppo_model(run_dir, device="cpu")
            act, _ = loaded.predict(np.zeros(7, dtype=np.float32), deterministic=True)
            self.assertEqual(act.shape, (1,))

            # Từ chối ghi đè thư mục đã tồn tại
            overwrite = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "train_ppo.py",
                    "--config",
                    str(cfg_path),
                    "--device",
                    "cpu",
                    "--output",
                    str(root / "runs"),
                ],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertNotEqual(overwrite.returncode, 0)

    def test_train_ppo_sde_vecnormalize_smoke_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = read_settings(default_config="configs/ppo_sde_stable.yaml")
            settings["agent"].update(
                {
                    "net_arch": {"pi": [16, 16], "vf": [16, 16]},
                    "n_envs": 2,
                    "n_steps": 16,
                    "batch_size": 8,
                    "n_epochs": 1,
                }
            )
            settings["training"].update(
                {
                    "total_timesteps": 32,
                    "eval_freq": 32,
                    "eval_days": 1,
                    "log_freq": 32,
                    "seeds": [0],
                }
            )
            settings.pop("environment")
            cfg_path = root / "ppo_sde_test.yaml"
            cfg_path.write_text(yaml.safe_dump(settings), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "train_ppo.py",
                    "--config",
                    str(cfg_path),
                    "--device",
                    "cpu",
                    "--output",
                    str(root / "runs"),
                ],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            run_dir = root / "runs/ppo_seed0"
            self.assertTrue((run_dir / "vecnormalize.pkl").is_file())

            sample_obs = np.array([0.5, 0.3, 0.2, 0.4, 0.0, 1.0, 1.0], dtype=np.float32)
            a1, _ = load_ppo_model(run_dir, device="cpu").predict(sample_obs, deterministic=True)
            a2, _ = load_ppo_model(run_dir, device="cpu").predict(sample_obs, deterministic=True)
            np.testing.assert_allclose(a1, a2, atol=1e-6)

    def test_custom_rollout_buffer_gae_and_discounted_returns(self):
        config = PPOConfig(
            backend="custom",
            net_arch={"pi": [16, 16], "vf": [16, 16]},
            n_envs=1,
            n_steps=3,
            batch_size=3,
            gamma=0.9,
            gae_lambda=1.0,
        )
        buf = RolloutBuffer(config, seed=0)
        # Bước 0 -> bước 1 trong cùng episode, bước 2 kết thúc ở giữa (episode_starts=[1, 0, 1])
        buf.add(np.zeros((1, 7)), np.zeros((1, 1)), np.array([1.0]), np.array([1.0]), np.array([0.5]), np.array([-0.1]))
        buf.add(np.ones((1, 7)), np.zeros((1, 1)), np.array([2.0]), np.array([0.0]), np.array([1.0]), np.array([-0.1]))
        buf.add(np.full((1, 7), 2.0), np.zeros((1, 1)), np.array([3.0]), np.array([1.0]), np.array([1.5]), np.array([-0.1]))

        # Khi gae_lambda=1.0 và bước cuối chưa done (last_values=4.0), returns phải khớp tổng thưởng chiết khấu có bootstrap
        buf.compute_returns_and_advantages(last_values=np.array([4.0]), dones=np.array([0.0]))
        expected_r2 = 3.0 + 0.9 * 4.0
        expected_r1 = 2.0  # bước 2 có episode_starts=1.0 nên không bootstrap qua ranh giới episode
        expected_r0 = 1.0 + 0.9 * expected_r1
        np.testing.assert_allclose(buf.returns[:, 0], [expected_r0, expected_r1, expected_r2], atol=1e-5)
        np.testing.assert_allclose(buf.advantages[:, 0], buf.returns[:, 0] - [0.5, 1.0, 1.5], atol=1e-5)

    def test_custom_ppo_separates_actor_critic_updates_clips_and_roundtrips(self):
        seed_everything(0)
        config = PPOConfig(
            backend="custom",
            net_arch={"pi": [16, 16], "vf": [16, 16]},
            n_envs=1,
            n_steps=8,
            batch_size=4,
            n_epochs=2,
            clip_range=0.2,
            ent_coef=0.0,
            normalize_advantage=False,
        )
        agent = PPOAgent(config=config, seed=0, device="cpu")
        rng = np.random.default_rng(42)
        obs_seq = rng.uniform(0.0, 1.0, size=(8, 1, 7)).astype(np.float32)
        for t in range(8):
            raw_act, env_act, val, logp = agent.act(obs_seq[t])
            self.assertTrue(np.all(np.abs(env_act) <= 1.0))
            agent.buffer.add(
                obs_seq[t],
                raw_act,
                np.array([-1.0], dtype=np.float32),
                np.array([1.0 if t == 0 else 0.0], dtype=np.float32),
                val,
                logp,
            )
        agent.compute_returns_and_advantages(
            last_values=np.asarray(agent.predict_value(obs_seq[-1]), dtype=np.float32),
            dones=np.array([0.0], dtype=np.float32),
        )

        pi_before = [p.detach().clone() for p in agent.policy.parameters()]
        vf_before = [p.detach().clone() for p in agent.value_fn.parameters()]

        # Line 6: update_policy chỉ đổi theta (policy), giữ nguyên phi (value_fn)
        pol_metrics = agent.update_policy(progress_remaining=1.0)
        self.assertTrue(all(np.isfinite(v) for v in pol_metrics.values()))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(pi_before, agent.policy.parameters())))
        for a, b in zip(vf_before, agent.value_fn.parameters()):
            torch.testing.assert_close(a, b)

        # Line 7: update_value chỉ đổi phi (value_fn), giữ nguyên theta (policy)
        pi_mid = [p.detach().clone() for p in agent.policy.parameters()]
        val_metrics = agent.update_value(progress_remaining=1.0)
        self.assertTrue(all(np.isfinite(v) for v in val_metrics.values()))
        for a, b in zip(pi_mid, agent.policy.parameters()):
            torch.testing.assert_close(a, b)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(vf_before, agent.value_fn.parameters())))

        # Kiểm chứng cơ chế clip PPO: khi ratio > 1 + eps với A > 0, mục tiêu bị chặn nên grad = 0
        clip_cfg = PPOConfig(
            backend="custom",
            net_arch={"pi": [8, 8], "vf": [8, 8]},
            n_envs=1,
            n_steps=2,
            batch_size=2,
            n_epochs=1,
            clip_range=0.2,
            ent_coef=0.0,
            normalize_advantage=False,
        )
        clip_agent = PPOAgent(config=clip_cfg, seed=1, device="cpu")
        obs_c = np.zeros((2, 7), dtype=np.float32)
        act_c = np.zeros((2, 1), dtype=np.float32)
        with torch.no_grad():
            cur_logp, _ = clip_agent.policy.evaluate(
                torch.as_tensor(obs_c), torch.as_tensor(act_c)
            )
        # Đặt old_log_probs nhỏ hơn để ratio = exp(cur - old) = 2.0 > 1.2, với advantage = +1.0
        old_logp_c = (cur_logp - float(np.log(2.0))).cpu().numpy()
        clip_agent.buffer.add(obs_c[0:1], act_c[0:1], np.array([1.0]), np.array([1.0]), np.array([0.0]), old_logp_c[0:1])
        clip_agent.buffer.add(obs_c[1:2], act_c[1:2], np.array([1.0]), np.array([0.0]), np.array([0.0]), old_logp_c[1:2])
        clip_agent.buffer.advantages[:] = 1.0
        clip_agent.buffer.returns[:] = 1.0
        pi_pre_clip = [p.detach().clone() for p in clip_agent.policy.parameters()]
        clip_metrics = clip_agent.update_policy(progress_remaining=1.0)
        self.assertAlmostEqual(clip_metrics["train/clip_fraction"], 1.0, places=5)
        for a, b in zip(pi_pre_clip, clip_agent.policy.parameters()):
            torch.testing.assert_close(a, b)

        # Kiểm chứng save / load .pt và predict deterministic
        with tempfile.TemporaryDirectory() as folder:
            ckpt = Path(folder) / "best.pt"
            agent.save(ckpt)
            restored = PPOAgent.load(ckpt, device="cpu")
            sample = np.array([0.5, 0.3, 0.2, 0.4, 0.0, 1.0, 1.0], dtype=np.float32)
            a_orig, _ = agent.predict(sample, deterministic=True)
            a_rest, _ = restored.predict(sample, deterministic=True)
            np.testing.assert_array_equal(a_orig, a_rest)
            with self.assertRaises(ValueError):
                restored.predict(np.full(7, np.nan, dtype=np.float32))

    def test_train_ppo_custom_cli_smoke_and_evaluate_all(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = read_settings(default_config="configs/ppo_custom.yaml")
            settings["agent"].update(
                {
                    "net_arch": {"pi": [16, 16], "vf": [16, 16]},
                    "n_envs": 2,
                    "n_steps": 16,
                    "batch_size": 8,
                    "n_epochs": 2,
                }
            )
            settings["training"].update(
                {
                    "total_timesteps": 64,
                    "eval_freq": 32,
                    "eval_days": 1,
                    "log_freq": 32,
                    "seeds": [0],
                }
            )
            settings.pop("environment")
            cfg_path = root / "ppo_custom_smoke.yaml"
            cfg_path.write_text(yaml.safe_dump(settings), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "train_ppo.py",
                    "--backend",
                    "custom",
                    "--config",
                    str(cfg_path),
                    "--device",
                    "cpu",
                    "--output",
                    str(root / "models"),
                ],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            run_dir = root / "models/ppo_custom_seed0"
            self.assertTrue((run_dir / "best.pt").is_file())
            self.assertTrue((run_dir / "last.pt").is_file())
            self.assertTrue((run_dir / "training.csv").is_file())
            self.assertTrue((run_dir / "validation.csv").is_file())
            self.assertTrue((run_dir / "learning_curve.png").is_file())

            summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["backend"], "custom")
            meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(infer_run_identity(meta), ("ppo", "custom", "ppo_custom"))

            train_df = pd.read_csv(run_dir / "training.csv")
            self.assertTrue(train_df["train_policy_gradient_loss"].notna().all())
            self.assertTrue(train_df["train_value_loss"].notna().all())

            sample_obs = np.array([0.5, 0.3, 0.2, 0.4, 0.0, 1.0, 1.0], dtype=np.float32)
            m1 = load_ppo_model(run_dir, device="cpu")
            fn, lbl = load_policy_from_run(run_dir, meta, device="cpu")
            self.assertEqual(lbl, "ppo_custom")
            np.testing.assert_allclose(m1.predict(sample_obs, deterministic=True)[0], fn(sample_obs, {}), atol=1e-6)

            eval_out = root / "eval_custom"
            r_eval = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "evaluate_all.py",
                    "--runs",
                    str(run_dir),
                    "--split",
                    "val",
                    "--scenarios",
                    "S1",
                    "S5",
                    "--max-days",
                    "1",
                    "--output",
                    str(eval_out),
                ],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(r_eval.returncode, 0, r_eval.stdout + r_eval.stderr)
            daily = pd.read_csv(eval_out / "daily_metrics.csv")
            self.assertIn("ppo_custom", set(daily["method"]))
            md = (eval_out / "report_table.md").read_text(encoding="utf-8")
            self.assertIn("PPO (Custom)", md)


if __name__ == "__main__":
    unittest.main()
