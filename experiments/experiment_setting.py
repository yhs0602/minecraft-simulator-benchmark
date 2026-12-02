# Shared by the CraftGround and MineRL experiments so both are measured the same way.
MAX_STEPS = 50_000  # measured steps, excluding warmup
WARMUP_STEPS = 2_048  # four PPO rollouts; distant chunks are still loading before this
N_STEPS = 512
RENDER_DISTANCE = 12  # MineRL 1.0 ships options.txt with 12
FOV = 70
DAY_TIME = 1000  # what "time set day" sets
WORLD_SEED = 12345
# x, y, z, yaw, pitch per Minecraft version, for WORLD_SEED. Spawn points differ between the
# simulators and between launches, so every run teleports here.
STARTS = {
    # Where MineRL 1.0 spawns; CraftGround 1.16.5 shows the same view from here.
    "1.16.5": (338.5, 71.0, 826.5, 0.0, 0.0),
    # One observed CraftGround 1.21 spawn. 1.21 terrain differs from 1.16.5.
    "1.21": (101.5, 144.0, -30.5, 0.0, 0.0),
}
