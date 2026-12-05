# Minecraft 26.3 PCM benchmark

Measured on 2026-12-05 using CraftGround revision [`710b805`](https://github.com/yhs0602/CraftGround/commit/710b80506183fbce951021925b82ba88e420c975).

## Training

On both hosts, held-out accuracy rose from 12/24 to 24/24. Initial training loss was 0.69315.

| Host | PyTorch | Training device | Final training loss | Held-out accuracy |
| --- | --- | --- | ---: | ---: |
| Mac Studio (M3 Ultra) | 2.13.0 | `mps:0` | 0.00722 | 24/24 |
| Ubuntu 24.04.5 (RTX 3060) | 2.11.0+cu128 | `cuda:0` | 0.00721 | 24/24 |

## PCM capture throughput

| Host | Workload | PCM off (FPS) | PCM on (FPS) | FPS change |
| --- | --- | ---: | ---: | ---: |
| Mac Studio (M3 Ultra) | No scripted sound | 468.7 | 448.6 | −4.3% |
| Mac Studio (M3 Ultra) | Pigstep | 495.3 | 461.8 | −6.8% |
| Ubuntu 24.04.5 (RTX 3060) | No scripted sound | 771.6 | 686.6 | −11.0% |
| Ubuntu 24.04.5 (RTX 3060) | Pigstep | 780.6 | 672.2 | −13.9% |

FPS is comparable between capture modes within each host and workload. The [run data](pcm_mc263.json) contains all timing blocks and training metrics.

The [PCM profile](pcm_mc263_profile.md) measures the OpenAL, socket, protobuf, and RGB readback costs separately.

## Method

- Both hosts used Minecraft 26.3 with OpenGL and RAW observations over a local socket. The Linux worker rendered offscreen through SDL on the RTX 3060.
- Each host played and captured its own clips in Minecraft. The classifier learned the two pitches from 48 clips and was evaluated on 24 newly recorded clips. Both used seed 0. The demo waited for six quiet observations between notes, then derived FFT magnitudes from the averaged stereo channels and trained on the selected GPU backend.
- The FPS workload timed `env.step()` in a stationary 64×64 flat world. Each workload used four separate client launches ordered off/on/on/off. Each launch warmed up for 2,048 steps and measured three 2,048-step blocks. The reported FPS is the median of six blocks per capture mode.
- The music workload requested Pigstep before each measured block. With capture enabled, the script checked for audible PCM before and after each block. Capture-off runs used CraftGround's normal muted setting. The difference measures end-to-end cost, including any extra mixing and the 8,820 bytes of PCM per observation.

## Reproduce

From the benchmark checkout, set `CRAFTGROUND` to the absolute path of the PCM-enabled CraftGround checkout. Use `--device cuda` for training on Linux. Both commands require a working Minecraft graphics backend.

```bash
export CRAFTGROUND_MC263_GRAPHICS_BACKEND=OPENGL
pixi run --locked env PYTHONPATH="$CRAFTGROUND/src:$PWD" \
  python -m experiments.pcm_tone_demo --mc-version 26.3 \
  --runtime "$CRAFTGROUND/minecraft/mc263" --device mps --output /tmp/pcm-train.json
pixi run --locked env PYTHONPATH="$CRAFTGROUND/src:$PWD" \
  python -m experiments.pcm_capture_benchmark --mc-version 26.3 \
  --runtime "$CRAFTGROUND/minecraft/mc263" --fps-only --output /tmp/pcm-fps.json
```

Replace `--fps-only` with `--music` and use a different output path to run the music workload. The reported overhead is specific to the 64×64 RAW workload, these OpenGL configurations, and seed 0.
