import craftground
import gymnasium as gym
from craftground import ActionSpaceVersion, InitialEnvironmentConfig
from craftground.initial_environment_config import DaylightMode, Difficulty
from craftground.screen_encoding_modes import ScreenEncodingMode

from experiments.check_vglrun import check_vglrun
from experiments.experiment_setting import FOV, RENDER_DISTANCE, STARTS


def make_craftground_env(
    port: int,
    width: int,
    height: int,
    screen_encoding_mode: ScreenEncodingMode,
    mc_version: str = "1.21",
    world_seed: int = 12345,
    verbose_python: bool = False,
    verbose_gradle: bool = False,
    verbose_jvm: bool = False,
) -> gym.Env:
    return craftground.make(
        port=port,
        mc_version=mc_version,
        initial_env_config=InitialEnvironmentConfig(
            image_width=width,
            image_height=height,
            hud_hidden=False,
            render_distance=RENDER_DISTANCE,
            fov=FOV,
            seed=str(world_seed),
            screen_encoding_mode=screen_encoding_mode,
            difficulty=Difficulty.HARD,  # MineRL 1.0 always creates HARD worlds
            # 26.2 and 26.3 have no fixed start yet and keep their own spawn.
            initial_extra_commands=(
                ["tp @p {} {} {} {} {}".format(*STARTS[mc_version])]
                if mc_version in STARTS
                else []
            ),
        ).set_daylight_cycle_mode(DaylightMode.ALWAYS_DAY),
        action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
        use_vglrun=check_vglrun(),
        verbose_python=verbose_python,
        verbose_gradle=verbose_gradle,
        verbose_jvm=verbose_jvm,
    )
