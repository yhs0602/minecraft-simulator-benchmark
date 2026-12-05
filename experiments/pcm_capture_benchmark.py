"""Measure CraftGround PCM capture throughput and compare audio at two tick rates."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import craftground
import numpy as np
from craftground.environment.action_space import no_op
from craftground.initial_environment_config import WorldType
from craftground.screen_encoding_modes import ScreenEncodingMode

SAMPLE_RATE = 44100
FRAMES_PER_STEP = 2205
PEAK_THRESHOLD = 100
MUSIC = "minecraft:music_disc.pigstep"


def start_env(runtime, mc_version, port, capture):
    os.environ["CRAFTGROUND_AUDIO_LOOPBACK"] = str(int(capture))
    return craftground.make(
        mc_version=mc_version,
        env_path=str(runtime),
        port=port,
        initial_env_config=craftground.InitialEnvironmentConfig(
            image_width=64,
            image_height=64,
            world_type=WorldType.SUPERFLAT,
            seed="0",
            render_distance=3,
            screen_encoding_mode=ScreenEncodingMode.RAW,
            initial_extra_commands=[
                "difficulty peaceful",
                "weather clear",
                "gamerule doMobSpawning false",
                "gamerule sendCommandFeedback false",
                "gamemode spectator @p",
                "stopsound @p",
            ],
        ),
        verbose_gradle=True,
    )


def measure_steps(env, action, steps):
    start = time.perf_counter()
    for _ in range(steps):
        observation, *_ = env.step(action)
    seconds = time.perf_counter() - start
    return observation["full"], steps / seconds


def read_pcm(full):
    audio = full.audio_waveform
    if (
        not full.HasField("audio_waveform")
        or audio.sample_rate != SAMPLE_RATE
        or audio.bits_per_sample != 16
        or audio.channels != 2
        or len(audio.pcm_data) != FRAMES_PER_STEP * 4
    ):
        raise RuntimeError("Unexpected 44.1 kHz stereo PCM payload")
    return np.frombuffer(audio.pcm_data, dtype="<i2").reshape(-1, 2).mean(axis=1)


def record(env, step, sound, pitch, frames):
    env.add_command("stopsound @p")
    for _ in range(8):
        step()
    env.add_command(f"execute at @p run playsound {sound} master @p ~ ~ ~ 1 {pitch}")
    recorded = []
    for _ in range(frames + 80):
        samples = read_pcm(step())
        if recorded or np.max(np.abs(samples)) >= PEAK_THRESHOLD:
            recorded.append(samples)
            if len(recorded) == frames:
                return np.concatenate(recorded)
    raise RuntimeError(f"No complete PCM clip for {sound} at pitch {pitch}")


def peak_hz(samples):
    # Zero padding and quadratic interpolation estimate the strongest frequency.
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples)), n=65536))
    bin_index = int(spectrum[1:-1].argmax()) + 1
    left, peak, right = np.log(spectrum[bin_index - 1 : bin_index + 2])
    return (bin_index + (left - right) / (2 * (left - 2 * peak + right))) * (
        SAMPLE_RATE / 65536
    )


def audio_probe(env, action, output):
    recordings = {}
    results = []
    for rate in (20, 10000):
        # CraftGround's client can exceed 20 steps/s even after `/tick rate 20`.
        def step(paced=rate == 20):
            start = time.perf_counter()
            observation, *_ = env.step(action)
            if paced:
                time.sleep(max(0, 1 / 20 - (time.perf_counter() - start)))
            return observation["full"]

        env.add_command(f"tick rate {rate}")
        for _ in range(16):
            first = step()
        start = time.perf_counter()
        for _ in range(40):
            last = step()
        fps = 40 / (time.perf_counter() - start)
        row = {"target_tick_rate": rate, "steps_per_second": fps}
        row["world_ticks_per_step"] = (last.world_time - first.world_time) / 40
        row["note_hz"] = {}
        for pitch in (0.5, 1, 2):
            samples = record(env, step, "minecraft:block.note_block.harp", pitch, 16)
            row["note_hz"][str(pitch)] = peak_hz(samples)
            recordings[f"note_{rate}_{pitch}"] = samples

        stream = record(env, step, MUSIC, 1, 80)
        recordings[f"stream_{rate}"] = stream
        row["stream_quiet_frames"] = int(
            (
                np.max(np.abs(stream.reshape(-1, FRAMES_PER_STEP)), axis=1)
                < PEAK_THRESHOLD
            ).sum()
        )
        results.append(row)
        print(json.dumps(row), flush=True)
    np.savez_compressed(output.with_suffix(".npz"), **recordings)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument(
        "--mc-version", choices=("1.21", "26.2", "26.3"), default="1.21"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--steps", type=int, default=2048, help="Steps per timing block"
    )
    parser.add_argument("--output", type=Path, required=True)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--music", action="store_true", help="Play music for the timed blocks"
    )
    workload.add_argument(
        "--audio-only", action="store_true", help="Skip the throughput benchmark"
    )
    workload.add_argument(
        "--fps-only", action="store_true", help="Skip the pitch and timing probe"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    action = no_op()
    if args.audio_only:
        env = start_env(
            args.runtime.resolve(), args.mc_version, args.port, capture=True
        )
        try:
            env.reset(seed=0)
            results = audio_probe(env, action, args.output)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
        finally:
            env.close()
        return

    sessions = []
    audio = []
    for session, capture in enumerate((False, True, True, False)):
        env = start_env(args.runtime.resolve(), args.mc_version, args.port, capture)
        try:
            env.reset(seed=0)
            full, _ = measure_steps(env, action, 2048)
            if full.HasField("audio_waveform") != capture:
                raise RuntimeError(f"Capture state does not match {capture=}")
            if capture:
                read_pcm(full)
            blocks = []
            for _ in range(3):
                if args.music:
                    env.add_command("stopsound @p")
                    measure_steps(env, action, 8)
                    env.add_command(
                        f"execute at @p run playsound {MUSIC} master @p ~ ~ ~ 1 1"
                    )
                    full, _ = measure_steps(env, action, 40)
                    if capture and np.max(np.abs(read_pcm(full))) < PEAK_THRESHOLD:
                        raise RuntimeError("Music did not start before the timed block")
                full, fps = measure_steps(env, action, args.steps)
                if (
                    args.music
                    and capture
                    and np.max(np.abs(read_pcm(full))) < PEAK_THRESHOLD
                ):
                    raise RuntimeError("Music was quiet at the end of the timed block")
                blocks.append(fps)
            entry = {"session": session, "capture": capture, "fps": blocks}
            sessions.append(entry)
            print(json.dumps(entry), flush=True)
            if session == 2 and not (args.music or args.fps_only):
                audio = audio_probe(env, action, args.output)
        finally:
            env.close()

    fps = {
        "on" if capture else "off": statistics.median(
            fps for row in sessions if row["capture"] == capture for fps in row["fps"]
        )
        for capture in (False, True)
    }
    result = {
        "minecraft_version": args.mc_version,
        "music": args.music,
        "steps_per_block": args.steps,
        "sessions": sessions,
        "median_fps": fps,
        "fps_change_pct": 100 * (fps["on"] / fps["off"] - 1),
        "audio_probe": audio,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
