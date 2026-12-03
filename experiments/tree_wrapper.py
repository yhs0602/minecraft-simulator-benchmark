import gymnasium
from typing import SupportsFloat, Any
from gymnasium.core import WrapperActType, WrapperObsType

try:
    from craftground.minecraft import no_op_v2
except ImportError:
    from craftground.environment.action_space import no_op_v2


class TreeWrapper(gymnasium.Wrapper):
    def __init__(self, env):
        self.env = env
        super().__init__(env)
        self.action_space = gymnasium.spaces.MultiDiscrete(
            [
                2,  # forward
                2,  # back
                2,  # left
                2,  # right
                2,  # jump
                2,  # sneak
                2,  # sprint
                2,  # attack
                25,  # pitch
                25,  # yaw
            ]
        )

    def step(
        self, action: WrapperActType
    ) -> tuple[WrapperObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        action_v2 = no_op_v2()
        # print(f"{action=}")
        # Movement keys are ignored (the action space keeps its shape). A random agent
        # that moves falls or drowns, and the simulators handle death differently.
        # Only the camera and attack reach the game, so the view stays in one place.
        action_v2["forward"] = 0
        action_v2["back"] = 0
        action_v2["left"] = 0
        action_v2["right"] = 0
        action_v2["jump"] = 0
        action_v2["sneak"] = 0
        action_v2["sprint"] = 0
        action_v2["attack"] = action[7]
        action_v2["camera_pitch"] = (action[8] - 12) * 15
        action_v2["camera_yaw"] = (action[9] - 12) * 15
        obs, reward, terminated, truncated, info = self.env.step(action_v2)
        return obs, reward, terminated, truncated, info
