import argparse
import platform

from craftground.screen_encoding_modes import ScreenEncodingMode
from craftground.wrappers.vision import VisionWrapper
from stable_baselines3.common import on_policy_algorithm
from stable_baselines3.common.vec_env import DummyVecEnv

from experiments.cpu_wrapper import CPUVisionWrapper
from experiments.make_craftground_env import make_craftground_env
from experiments.measure import FpsRecorder, add_common_args, parse_size, start_wandb
from experiments.runner import LOADS, default_device, run_load
from experiments.tree_wrapper import TreeWrapper

MODES = {
    "raw": ScreenEncodingMode.RAW,
    "zerocopy": ScreenEncodingMode.ZEROCOPY_TORCH,
}


def make_vec_env(args, width: int, height: int):
    env = make_craftground_env(
        port=args.port,
        width=width,
        height=height,
        screen_encoding_mode=MODES[args.mode],
        mc_version=args.mc_version,
        world_seed=args.world_seed,
    )
    env = VisionWrapper(env, x_dim=width, y_dim=height)
    env = TreeWrapper(env)

    if args.load != "optimized_ppo":
        # Everything but optimized_ppo goes through SB3's NumPy interface.
        if args.mode == "zerocopy":
            env = CPUVisionWrapper(env)
        return DummyVecEnv([lambda: env])

    from experiments.optim_dummy_vec_env import (
        DummyTensorVecEnv,
        TensorRolloutBuffer,
        patched_obs_as_tensor,
    )
    from experiments.transpose_vision_wrapper import TransposeVisionWrapper

    env = TransposeVisionWrapper(env, x_dim=width, y_dim=height)
    on_policy_algorithm.obs_as_tensor = patched_obs_as_tensor
    on_policy_algorithm.RolloutBuffer = TensorRolloutBuffer
    return DummyTensorVecEnv([lambda: env])


def main():
    parser = argparse.ArgumentParser(description="CraftGround performance experiment.")
    parser.add_argument("--mode", choices=list(MODES), required=True)
    parser.add_argument(
        "--mc-version", choices=["1.16.5", "1.21", "26.2", "26.3"], default="1.21"
    )
    parser.add_argument("--load", choices=[*LOADS, "optimized_ppo"], required=True)
    parser.add_argument("--port", type=int, default=8001)
    add_common_args(parser)
    args = parser.parse_args()
    if args.device is None:
        args.device = default_device()

    width, height = parse_size(args.image_width)
    if "sbx" in args.load and args.device == "cpu":
        import jax

        jax.config.update("jax_platform_name", "cpu")

    apple = "apple-" if platform.system() == "Darwin" else ""
    group = f"v4-craftground-{apple}{args.mc_version}-{args.mode}-{width}-{height}-{args.load}"
    run = start_wandb(args, group)
    recorder = FpsRecorder(
        args,
        {
            "simulator": "craftground",
            "mc_version": args.mc_version,
            "mode": args.mode,
            "width": width,
            "height": height,
            "load": args.load,
            "device": args.device,
        },
        run,
    )
    load = "ppo" if args.load == "optimized_ppo" else args.load
    try:
        run_load(args, make_vec_env(args, width, height), load, recorder, group)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
