"""Huấn luyện Recurrent PPO (LSTM, Truncated BPTT) tự viết — phần việc của Lý Đình Sơn.

Mã giả: docs/SON-recurrentPPO.md. File này cài [Dòng 1] (vòng lặp iteration) và [Dòng 23];
các dòng còn lại nằm trong sems_rl/agents/recurrent_ppo.py.

LƯU Ý: script mới chỉ được viết, CHƯA chạy thử. Nên chạy smoke test trước khi huấn luyện thật:
  python train_recurrent_ppo.py --seeds 0 --steps 3840 --eval-freq 1920 --eval-days 2 --output runs/recurrent_ppo_smoke

Huấn luyện chính thức (300.000 bước x 5 seed theo configs/recurrent_ppo.yaml):
  python train_recurrent_ppo.py --output runs/recurrent_ppo

Không tự đánh giá trên test; mô hình tốt nhất chọn theo validation (adjusted_total_cost_vnd_mean).
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except (ImportError, ModuleNotFoundError):
    class SummaryWriter:  # type: ignore
        def __init__(self, *args, **kwargs): pass
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass
        def flush(self): pass

from sems_rl.agents.recurrent_ppo import RecurrentPPOAgent, RecurrentPPOConfig
from sems_rl.experiments.protocol import (
    ROOT,
    evaluate_policy,
    experiment_metadata,
    format_rel_path,
    make_env,
    plot_learning_curve,
    read_settings,
    scenario_days,
    seed_everything,
    summarize_days,
    write_json,
)


LOG_KEYS = (
    "rollout_reward_mean", "rollout_episodes", "policy_loss", "value_loss", "entropy",
    "approx_kl", "clip_fraction", "explained_variance", "std", "epochs_run", "n_sequences",
    "learning_rate",
)


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    """Ghi nối từng dòng để vẫn xem được log khi đang huấn luyện."""
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def check_spaces(env: Any, config: RecurrentPPOConfig) -> None:
    if env.observation_space.shape != (config.observation_dim,):
        raise ValueError(
            f"Số chiều quan sát ({env.observation_space.shape}) khác cấu hình ({config.observation_dim})."
        )
    if env.action_space.shape != (config.action_dim,):
        raise ValueError(
            f"Số chiều hành động ({env.action_space.shape}) khác cấu hình ({config.action_dim})."
        )


class RecurrentPPORecorder:
    """Đánh giá trên validation (qua protocol.evaluate_policy để hidden được reset mỗi ngày),
    lưu best.pt / last.pt và log huấn luyện."""

    def __init__(self, run_dir: Path, settings: Dict[str, Any], seed: int, pipeline: Any):
        self.run_dir = Path(run_dir)
        self.settings = settings
        self.seed = seed
        self.writer = SummaryWriter(str(self.run_dir / "tensorboard"))
        self.eval_env = make_env(settings, split="val", scenario="S5", data_pipeline=pipeline)
        self.days = scenario_days(self.eval_env, "val", "S5", settings["training"]["eval_days"])
        self.best_score = float("inf")
        self.best_step = 0
        self.last_eval_step = -1
        self.started = time.perf_counter()

    def validate(self, agent: RecurrentPPOAgent, step: int) -> None:
        if step == self.last_eval_step:
            return
        frame, _ = evaluate_policy(
            agent, self.eval_env, self.days, seed=0,
            initial_soc=float(self.settings["evaluation"]["initial_soc"]),
        )
        agent.reset_state()  # không để hidden suy luận sót lại sau khi đánh giá
        summary = summarize_days(frame)
        score = summary["adjusted_total_cost_vnd_mean"]
        append_csv(self.run_dir / "validation.csv", {"step": int(step), **summary})
        for name, value in summary.items():
            if np.isfinite(value):
                self.writer.add_scalar(f"validation/{name}", value, step)
        if score < self.best_score:
            self.best_score, self.best_step = score, int(step)
            agent.save(self.run_dir / "best.pt")
            frame.to_csv(self.run_dir / "best_validation_days.csv", index=False)
        self.last_eval_step = int(step)
        self.writer.flush()
        print(
            f"  Bước {step:>7,} | Val thưởng={summary['episode_reward_mean']:.3f}"
            f" | Tổng ĐC={score:,.0f} đ | Tốt nhất tại {self.best_step:,}",
            flush=True,
        )

    def progress(self, step: int, metrics: Dict[str, float]) -> None:
        row: Dict[str, Any] = {
            "step": int(step), "elapsed_seconds": round(time.perf_counter() - self.started, 3),
        }
        for key in LOG_KEYS:
            value = metrics.get(key)
            row[key] = float(value) if value is not None and np.isfinite(value) else None
            if row[key] is not None:
                self.writer.add_scalar("train/" + key, row[key], step)
        append_csv(self.run_dir / "training.csv", row)

    def finish(self, agent: RecurrentPPOAgent, step: int) -> None:
        if not (self.run_dir / "training.csv").exists():
            self.progress(step, {})
        self.validate(agent, step)
        agent.save(self.run_dir / "last.pt")
        write_json(self.run_dir / "training_summary.json", {
            "algorithm": "recurrent_ppo",
            "backend": "custom",
            "total_timesteps": int(step),
            "best_step": int(self.best_step),
            "best_validation_adjusted_total_cost_vnd": float(self.best_score),
            "validation_days": len(self.days),
            "training_seed": int(self.seed),
            "elapsed_seconds": float(time.perf_counter() - self.started),
            "test_used_for_selection": False,
            "resume_supported": False,
        })
        self.writer.close()
        self.eval_env.close()
        plot_learning_curve(self.run_dir)


def make_train_envs(settings: Dict[str, Any], config: RecurrentPPOConfig, seed: int):
    """[Dòng 2] W worker = n_envs môi trường train dùng chung DataPipeline; seed riêng từng worker."""
    first = make_env(settings, split="train", scenario="S5")
    check_spaces(first, config)
    pipeline = first.unwrapped.data_pipeline
    envs: List[Any] = [first] + [
        make_env(settings, split="train", scenario="S5", data_pipeline=pipeline)
        for _ in range(config.n_envs - 1)
    ]
    observations = np.stack([env.reset(seed=seed + w)[0] for w, env in enumerate(envs)])
    for w, env in enumerate(envs):
        env.action_space.seed(seed + w)
    episode_starts = np.ones(config.n_envs, np.float32)  # bước đầu tiên luôn là đầu episode
    return envs, observations.astype(np.float32), episode_starts, pipeline


def train(settings: Dict[str, Any], seed: int, device: str, run_dir: Path) -> None:
    config = RecurrentPPOConfig(**settings["agent"])
    training = settings["training"]
    agent = RecurrentPPOAgent(config, seed, device)
    envs, observations, episode_starts, pipeline = make_train_envs(settings, config, seed)
    recorder = RecurrentPPORecorder(run_dir, settings, seed, pipeline)
    recorder.validate(agent, 0)

    total = int(training["total_timesteps"])
    log_freq, eval_freq = int(training["log_freq"]), int(training["eval_freq"])
    next_log, next_eval = log_freq, eval_freq

    # [Dòng 1] for iteration = 1, 2, ... (đến khi đủ total_timesteps)
    while agent.num_timesteps < total:
        # [Dòng 2-4] W worker chạy π_θold T bước
        observations, episode_starts, rollout_stats = agent.collect_rollouts(
            envs, observations, episode_starts
        )
        # [Dòng 5-21] GAE, cắt chuỗi, các epoch tối ưu L^mask
        train_stats = agent.train_on_rollout()
        step = agent.num_timesteps
        if step >= next_log:
            recorder.progress(step, {**rollout_stats, **train_stats})
            while next_log <= step:
                next_log += log_freq
        if step >= next_eval:
            recorder.validate(agent, step)
            while next_eval <= step:
                next_eval += eval_freq
    # [Dòng 23] end for

    recorder.finish(agent, agent.num_timesteps)
    for env in envs:
        env.close()


def parse_sequence_length(text: str):
    if text.lower() in ("none", "null", "episode"):
        return None
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("sequence_length phải >= 1 hoặc 'none'.")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/recurrent_ppo.yaml")
    parser.add_argument("--env-config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--steps", type=int, help="Tổng số bước môi trường mỗi seed")
    parser.add_argument("--eval-freq", type=int)
    parser.add_argument("--eval-days", type=int)
    parser.add_argument("--sequence-length", type=str,
                        help="Độ dài chuỗi BPTT cố định, hoặc 'none' để chuỗi = episode")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=Path("runs/recurrent_ppo"))
    args = parser.parse_args()

    settings = read_settings(args.config, args.env_config, default_config="configs/recurrent_ppo.yaml")
    for argument, key in ((args.steps, "total_timesteps"), (args.eval_freq, "eval_freq"),
                          (args.eval_days, "eval_days")):
        if argument is not None:
            settings["training"][key] = argument
    if args.seeds is not None:
        settings["training"]["seeds"] = args.seeds
    if args.sequence_length is not None:
        try:
            settings["agent"]["sequence_length"] = parse_sequence_length(args.sequence_length)
        except (ValueError, argparse.ArgumentTypeError) as error:
            parser.error(f"--sequence-length không hợp lệ: {error}")
    try:
        config = RecurrentPPOConfig(**settings["agent"])
    except (TypeError, ValueError) as error:
        parser.error(f"Cấu hình Recurrent PPO không hợp lệ: {error}")
    training = settings["training"]
    if any(training[key] < 1 for key in (
        "total_timesteps", "eval_freq", "eval_days", "log_freq", "torch_threads"
    )):
        parser.error("Số bước, tần suất, số ngày và số luồng phải dương.")
    if len(set(training["seeds"])) != len(training["seeds"]) or min(training["seeds"]) < 0:
        parser.error("Seed phải không âm và không lặp.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Không có CUDA; hãy dùng --device cpu.")
    # Lưu tham số thực dùng sau các ghi đè ở dòng lệnh.
    settings["agent"] = config.to_dict()

    for seed in training["seeds"]:
        run_dir = args.output / f"recurrent_ppo_seed{seed}"
        if run_dir.exists() and any(run_dir.iterdir()):
            parser.error(f"Thư mục đã có kết quả: {run_dir}. Hãy chọn --output khác.")
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(seed, training["torch_threads"])
        metadata = experiment_metadata(settings, method="recurrent_ppo", backend="custom", seed=seed)
        metadata["device"] = args.device
        write_json(run_dir / "metadata.json", metadata)
        print(
            f"[Recurrent PPO] Seed={seed} | Device={args.device} | Steps={training['total_timesteps']:,}"
            f" | W={config.n_envs} | T={config.n_steps} | sequence_length={config.sequence_length}",
            flush=True,
        )
        train(settings, seed, args.device, run_dir)
        print(f"Đã lưu kết quả tại {format_rel_path(run_dir)}", flush=True)


if __name__ == "__main__":
    main()
