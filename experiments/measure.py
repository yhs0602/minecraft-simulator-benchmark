"""FPS measurement and result logging shared by every experiment script."""

import argparse
import csv
import datetime
import platform
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from experiments.experiment_setting import MAX_STEPS, WARMUP_STEPS, WORLD_SEED

REPO = Path(__file__).resolve().parent.parent


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--image_width", choices=["64x64", "114x64", "640x360"], required=True
    )
    parser.add_argument(
        "--device", default=None, help="torch/jax device (default: cuda:0, mps or cpu)"
    )
    parser.add_argument(
        "--max-steps", type=int, default=MAX_STEPS, help="Measured steps."
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=WARMUP_STEPS,
        help="Steps run before the timer starts.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Agent seed.")
    parser.add_argument("--world-seed", type=int, default=WORLD_SEED)
    parser.add_argument("--output", default=str(REPO / "results" / "fps.csv"))
    parser.add_argument("--wandb", action="store_true", help="Also log to wandb.")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument(
        "--wandb-project", default="minecraft-envs-performance-comparison"
    )


def parse_size(image_width: str) -> tuple[int, int]:
    width, height = image_width.split("x")
    return int(width), int(height)


def start_wandb(args, group: str):
    if not args.wandb:
        return None
    import wandb

    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=group,
        config=vars(args),
        sync_tensorboard=True,
        monitor_gym=True,
        save_code=True,
    )


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return ""


def _command_output(command: list[str]) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, check=True, cwd=REPO
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


class FpsRecorder:
    """Counts environment steps between start() and finish() and appends a CSV row."""

    def __init__(self, args, row: dict, wandb_run=None):
        self.args = args
        self.row = row
        self.wandb_run = wandb_run
        self.steps = 0
        # A death or an episode reset changes what is rendered; recorded per run
        self.resets = 0
        self.dead_steps = 0
        self.started_at = None

    def start(self) -> None:
        if self.started_at is None:
            self.started_at = time.perf_counter()

    def tick(self, dones, infos) -> None:
        if self.started_at is None:
            return
        self.steps += 1
        self.resets += int(dones[0])
        # CraftGround stays on the death screen; MineRL ends the episode instead
        full = infos[0].get("full")
        self.dead_steps += int(full is not None and full.is_dead)
        if self.steps % 4096 == 0:
            fps = self.steps / (time.perf_counter() - self.started_at)
            print(f"step {self.steps}: {fps:.1f} FPS")
            if self.wandb_run is not None:
                self.wandb_run.log({"time/fps": fps, "time/iterations": self.steps})

    def finish(self) -> float:
        if self.started_at is None or self.steps == 0:
            raise RuntimeError("No steps were measured; check --warmup and --max-steps")
        seconds = time.perf_counter() - self.started_at
        fps = self.steps / seconds
        row = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"
            ),
            **self.row,
            "seed": self.args.seed,
            "world_seed": self.args.world_seed,
            "warmup_steps": self.args.warmup,
            "steps": self.steps,
            "seconds": f"{seconds:.3f}",
            "fps": f"{fps:.2f}",
            "resets": self.resets,
            "dead_steps": self.dead_steps,
            "platform": platform.system(),
            "gpu": _command_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"]
            ),
            "craftground": _package_version("craftground"),
            "minerl": _package_version("minerl"),
            "torch": _package_version("torch"),
            "commit": _command_output(["git", "rev-parse", "--short", "HEAD"]),
        }
        path = Path(self.args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        with path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if is_new:
                writer.writeheader()
            writer.writerow(row)
        print(f"RESULT {row}")
        if self.wandb_run is not None:
            self.wandb_run.summary["time/fps"] = fps
        return fps


class _FpsCallback(BaseCallback):
    def __init__(self, recorder: FpsRecorder, warmup: int):
        super().__init__()
        self.recorder = recorder
        self.warmup = warmup

    def _on_rollout_start(self) -> None:
        # Starting between rollouts counts every measured rollout with its update.
        if self.num_timesteps >= self.warmup:
            self.recorder.start()

    def _on_step(self) -> bool:
        self.recorder.tick(self.locals["dones"], self.locals["infos"])
        return True


def run_noop_loop(env, noop, recorder: FpsRecorder, warmup: int, steps: int) -> None:
    """`env` is a VecEnv with one environment."""
    env.reset()
    for i in range(warmup + steps):
        if i == warmup:
            recorder.start()
        _, _, dones, infos = env.step(noop)
        recorder.tick(dones, infos)
    recorder.finish()


def run_learning(model, recorder: FpsRecorder, warmup: int, steps: int, callbacks=()):
    model.learn(
        total_timesteps=warmup + steps,
        callback=[_FpsCallback(recorder, warmup), *callbacks],
    )
    recorder.finish()
