"""Learn to tell low and high Minecraft note-block pitches apart from PCM."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

PITCHES = (0.5, 2.0)
SAMPLE_RATE = 44100
FRAMES_PER_OBSERVATION = 2205
MIN_TONE_PEAK = 100 / 32768


def read_pcm(observation):
    full = observation["full"]
    if not full.HasField("audio_waveform"):
        raise RuntimeError(
            "Minecraft did not return PCM. Check the runtime and OpenAL loopback."
        )
    audio = full.audio_waveform
    if (
        audio.sample_rate != SAMPLE_RATE
        or audio.bits_per_sample != 16
        or audio.channels != 2
        or audio.num_samples != FRAMES_PER_OBSERVATION
        or len(audio.pcm_data) != audio.num_samples * audio.channels * 2
    ):
        raise RuntimeError("Unexpected PCM format in the CraftGround observation.")
    stereo = np.frombuffer(audio.pcm_data, dtype="<i2").reshape(-1, 2)
    return stereo.mean(axis=1, dtype=np.float32) / 32768


def record_note(env, action, pitch, volume):
    env.add_command("stopsound @p")
    quiet_frames = 0
    for _ in range(40):
        observation, *_ = env.step(action)
        if np.max(np.abs(read_pcm(observation))) < MIN_TONE_PEAK:
            quiet_frames += 1
            if quiet_frames == 6:
                break
        else:
            quiet_frames = 0
    else:
        raise RuntimeError("PCM did not settle after stopping the previous sound.")

    env.add_command(
        "execute at @p run playsound minecraft:block.note_block.harp "
        f"master @p ~ ~ ~ {volume:.2f} {pitch}"
    )
    for _ in range(40):
        observation, *_ = env.step(action)
        samples = read_pcm(observation)
        if np.max(np.abs(samples)) >= MIN_TONE_PEAK:
            # Wait until the sound has started, then keep the strongest of three frames.
            frames = [samples]
            for _ in range(2):
                observation, *_ = env.step(action)
                frames.append(read_pcm(observation))
            return max(frames, key=lambda frame: np.dot(frame, frame))
    raise RuntimeError(f"No audible PCM after playing the note at pitch {pitch}.")


def collect_split(env, action, examples_per_pitch, rng):
    labels = list(range(len(PITCHES))) * examples_per_pitch
    rng.shuffle(labels)
    frames = [
        record_note(env, action, PITCHES[label], rng.uniform(0.4, 1.0))
        for label in labels
    ]
    return np.stack(frames), np.asarray(labels, dtype=np.int64)


def spectrum(frames):
    window = np.hanning(FRAMES_PER_OBSERVATION)
    # Keep frequencies up to about 2.5 kHz and normalize away loudness.
    magnitude = np.abs(np.fft.rfft(frames * window, axis=1))[:, 1:129]
    return (magnitude / magnitude.sum(axis=1, keepdims=True)).astype(np.float32)


def train_classifier(train, test, device):
    train_frames, train_labels = train
    test_frames, test_labels = test
    train_x = torch.from_numpy(spectrum(train_frames)).to(device)
    test_x = torch.from_numpy(spectrum(test_frames)).to(device)
    train_y = torch.from_numpy(train_labels).to(device)
    test_y = torch.from_numpy(test_labels).to(device)

    model = torch.nn.Linear(train_x.shape[1], len(PITCHES), device=device)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        initial_loss = loss_fn(model(train_x), train_y).item()
        initial_accuracy = (model(test_x).argmax(1) == test_y).float().mean().item()
    for _ in range(80):
        optimizer.zero_grad()
        loss_fn(model(train_x), train_y).backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = loss_fn(model(train_x), train_y).item()
        correct = int((model(test_x).argmax(1) == test_y).sum().item())
    return {
        "device": str(model.weight.device),
        "train_examples": len(train_y),
        "test_examples": len(test_y),
        "initial_train_loss": initial_loss,
        "final_train_loss": final_loss,
        "initial_test_accuracy": initial_accuracy,
        "test_correct": correct,
        "test_accuracy": correct / len(test_y),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument(
        "--mc-version", choices=("1.21", "26.2", "26.3"), default="1.21"
    )
    parser.add_argument(
        "--runtime",
        type=Path,
        help="Override the installed runtime with a Gradle directory",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, help="Write metrics as JSON")
    parser.add_argument("--verbose-gradle", action="store_true")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch environment")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")

    import craftground
    from craftground.environment.action_space import no_op
    from craftground.initial_environment_config import WorldType
    from craftground.proto.observation_space_pb2 import ObservationSpaceMessage
    from craftground.screen_encoding_modes import ScreenEncodingMode

    if "audio_waveform" not in ObservationSpaceMessage.DESCRIPTOR.fields_by_name:
        parser.error("This example requires the PCM-enabled CraftGround Python package")

    os.environ["CRAFTGROUND_AUDIO_LOOPBACK"] = "1"
    env = craftground.make(
        mc_version=args.mc_version,
        env_path=str(args.runtime.resolve()) if args.runtime else None,
        port=args.port,
        verbose_gradle=args.verbose_gradle,
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=64,
            image_height=64,
            world_type=WorldType.SUPERFLAT,
            seed=str(args.seed),
            render_distance=3,
            screen_encoding_mode=ScreenEncodingMode.RAW,
            initial_extra_commands=[
                "difficulty peaceful",
                "weather clear",
                "gamerule doMobSpawning false",
                "gamemode spectator @p",
            ],
        ),
    )
    try:
        observation, _ = env.reset(seed=args.seed)
        read_pcm(observation)
        print("Recording training and held-out notes from Minecraft", flush=True)
        rng = random.Random(args.seed)
        train = collect_split(env, no_op(), examples_per_pitch=24, rng=rng)
        test = collect_split(env, no_op(), examples_per_pitch=12, rng=rng)
    finally:
        env.close()

    metrics = train_classifier(train, test, torch.device(args.device))
    if args.device == "cuda":
        metrics["gpu"] = torch.cuda.get_device_name()
    metrics["torch_version"] = str(torch.__version__)
    metrics["minecraft_version"] = args.mc_version
    metrics["seed"] = args.seed
    result = json.dumps(metrics, indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n")
    if metrics["test_accuracy"] < 0.9 or not (
        metrics["final_train_loss"] < metrics["initial_train_loss"]
    ):
        raise SystemExit("The PCM tone classifier did not pass validation.")


if __name__ == "__main__":
    main()
