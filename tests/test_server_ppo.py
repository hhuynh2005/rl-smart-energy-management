"""Kiểm thử chế độ PPO và API /api/compare của server.py."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

import server
from sems_rl.agents.ppo import PPOAgent, PPOConfig

S1 = "S1: Ngày làm việc điển hình (Typical Weekday)"
S5 = "S5: Tùy chọn ngày tự do (Custom Date Picker)"


class ServerPPOTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def custom_checkpoint(self):
        path = self.root / "best.pt"
        cfg = PPOConfig(
            backend="custom",
            net_arch={"pi": [16, 16], "vf": [16, 16]},
            n_envs=1,
            n_steps=4,
            batch_size=2,
            n_epochs=1,
        )
        PPOAgent(cfg, seed=0, device="cpu").save(path)
        return path

    def test_scenarios_endpoint_lists_ppo_policy(self):
        payload = server.get_scenarios()
        policy_ids = {p["id"] for p in payload["policies"]}
        self.assertIn("ppo", policy_ids)

    def test_ppo_mode_simulates_custom_pt_and_train_split(self):
        ckpt = self.custom_checkpoint()
        with patch.dict(os.environ, {"SEMS_PPO_CHECKPOINT": str(ckpt)}):
            res = server.simulate(
                server.SimulationRequest(
                    scenario=S5,
                    split="train",
                    target_day=5,
                    policy_mode="ppo",
                    initial_soc=0.5,
                )
            )
        self.assertEqual(res["policy_mode"], "ppo")
        self.assertEqual(res["split"], "train")
        self.assertEqual(res["target_day"], 5)
        self.assertEqual(len(res["timeline"]), 96)
        for step in res["timeline"]:
            self.assertIn("ppo", step)
            self.assertGreaterEqual(step["ppo"]["action_raw"], -1.0)
            self.assertLessEqual(step["ppo"]["action_raw"], 1.0)
        frame = server.flatten_timeline(res["timeline"])
        self.assertIn("ppo_action_raw", frame.columns)
        self.assertNotIn("ppo", frame.columns)

    def test_compare_endpoint_returns_bar_chart_items_without_ddqn(self):
        ckpt = self.custom_checkpoint()
        missing_ddqn = self.root / "no_ddqn.pt"
        with patch.dict(
            os.environ,
            {"SEMS_PPO_CHECKPOINT": str(ckpt), "SEMS_DDQN_CHECKPOINT": str(missing_ddqn)},
        ):
            cmp_res = server.compare_policies(
                server.SimulationRequest(scenario=S1, policy_mode="ppo", initial_soc=0.5)
            )
        ids = [it["id"] for it in cmp_res["items"]]
        self.assertEqual(ids, ["nobat", "rbc", "ppo"])
        for it in cmp_res["items"]:
            self.assertIn("daily_cost_j", it)
            self.assertIn("cost_saving_pct", it)

    def test_bundled_demo_checkpoint_runs_after_fresh_pull(self):
        demo_pt = Path(server.__file__).resolve().parent / "assets" / "ppo_demo_seed0.pt"
        self.assertTrue(demo_pt.is_file())
        with patch.dict(os.environ, {"SEMS_PPO_CHECKPOINT": str(demo_pt)}):
            res = server.simulate(server.SimulationRequest(scenario=S1, policy_mode="ppo", initial_soc=0.5))
        self.assertEqual(len(res["timeline"]), 96)
        self.assertAlmostEqual(res["kpi_metrics"]["daily_cost_j"], 475489.42, places=1)

    def test_missing_ppo_checkpoint_raises_404(self):
        with patch.dict(os.environ, {"SEMS_PPO_CHECKPOINT": str(self.root / "missing.pt")}):
            with self.assertRaises(HTTPException) as caught:
                server.simulate(server.SimulationRequest(scenario=S1, policy_mode="ppo"))
        self.assertEqual(caught.exception.status_code, 404)
        self.assertIn("PPO", caught.exception.detail)


if __name__ == "__main__":
    unittest.main()
