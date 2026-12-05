# Optimizing Minecraft Simulations: Performance Comparison between Malmö and CraftGround
This experiment compares the performance of [Malmö](https://github.com/microsoft/malmo) and [Craftground](https://github.com/yhs0602/CraftGround) in terms of FPS and memory usage. Here we use [MineRL](https://github.com/minerllabs/minerl) which is based on Malmö, because MineRL is most widely used in the research community.

## Caveats
While CraftGround shows significant performance improvements in certain scenarios, there are some caveats to consider:

1. **Feature Gaps**
   - CraftGround currently does not support some advanced features available in Malmö-based environments, such as multi-agent scenarios, custom mission scripting, or integration with specific competitions like IGLU 2021.
   - The API interface of CraftGround differs significantly from Malmö, requiring users to adapt their codebase to use it effectively.
2. **Experimental Nature**: 
    - CraftGround is a relatively new framework and is still under active development. As a result, some features may be less stable or lack documentation compared to mature Malmö-based environments.
    - Certain optimizations, such as ZeroCopy mode, achieve high performance by bypassing abstractions and safety checks, which might introduce unexpected behavior in complex scenarios.
    - The ecosystem and community support for CraftGround are still growing, and users may encounter fewer readily available resources or troubleshooting guides compared to MineRL or Malmö.
  
> We are exploring the possibility of providing extensions for Malmö-based environments, such as MineRL, to enable the use of CraftGround as a backend with minimal code changes. This could enhance compatibility and performance for users looking for alternative backend solutions.


## Configurations
- Targets: Malmö (MineRL 1.0) vs CraftGround 2.9.1 RAW vs CraftGround 2.9.1 ZeroCopy
- Minecraft versions: MineRL 1.0 runs 1.16.5 ([MineRL versions](https://github.com/minerllabs/minerl/blob/cdeae668c2f334e3c9117adf651b5a94436b45f8/docs/source/notes/versions.rst)). CraftGround runs 1.16.5 (same-version comparison), 1.21 (default), 26.2 and 26.3.
- Steps: 50,000 measured, after 2,048 warmup steps
- Image size: 64x64, 114x64, 640x360
- Loads: `simulation`, `render` (records video), `ppo`, `render_ppo` (SB3), `optimized_ppo` (CraftGround, observations stay tensors), `sbx-ppo`, `render_sbx-ppo` (SBX)
- Metric: FPS = measured environment steps / wall-clock seconds, PPO updates included. Memory is not measured.

The `optimized_render`, `optimized_render_ppo`, `optimized_sbx-ppo` and `optimized_render_sbx-ppo` loads were removed: they either could not run or ran the same code as the unoptimized load.

### What is matched between the simulators

| Setting | Value | Note |
| --- | --- | --- |
| World seed | 12345 | `--world-seed` |
| Start position | 1.16.5: 338.5, 71, 826.5 (yaw 0, pitch 0) | MineRL's spawn for that seed. CraftGround 1.21 starts at its own fixed point (101.5, 144, -30.5): its terrain differs, so its view is not the same as MineRL's. 26.2 and 26.3 have no fixed start yet. Update `STARTS` when changing the seed. |
| Render distance | 12 | MineRL's default |
| FOV | 70 | |
| Time | 1000, daylight cycle stopped | |
| Difficulty | hard | MineRL always creates hard worlds |
| HUD | shown | |
| Actions | the same `MultiDiscrete` wrapper | Only camera and attack reach the game. Movement keys are ignored so a random PPO agent cannot fall or drown, and chunk loading while moving is not measured. |

Not matched: MineRL ships `options.txt` with vsync on and `maxFps:120` (CraftGround turns vsync off with no limit), and shows the vanilla tutorial popup. MineRL is run as shipped.

## Environment Setup
Both environments are locked with [Pixi](https://pixi.sh) 0.85 or later (`pixi.toml`, `pixi.lock`).

```bash
# CraftGround (Linux x86_64 with CUDA, or Apple Silicon)
pixi install --locked
pixi run python -m experiments.craftground_exp --mode raw --mc-version 1.16.5 --image_width 64x64 --load simulation
```

```bash
# MineRL 1.0 (Linux only). install-minerl builds Minecraft from source at a pinned commit and takes several minutes.
pixi install --locked -e minerl
pixi run -e minerl install-minerl
pixi run -e minerl python -m experiments.minerl100_exp --image_width 64x64 --load simulation
```

`./run_matrix.sh` runs the whole comparison and resumes where it stopped. Each row records `resets` and `dead_steps`; a dead player or a new episode changes what is rendered.

Results are appended to `results/fps.csv` (`--output` to change it). Add `--wandb --wandb-entity <you>` to also log to Weights & Biases.

SBX and JAX are not in the locked environments; the `sbx` loads need `sbx-rl` and `jax` installed on top.

### PCM training demo (Minecraft 1.21, 26.2, and 26.3)

[`experiments/pcm_tone_demo.py`](experiments/pcm_tone_demo.py) trains a linear classifier to distinguish two pitches of the same Minecraft note-block sound. Minecraft plays and records every example through OpenAL loopback. The model sees a normalized spectrum from 50 ms of 44.1 kHz, 16-bit stereo PCM in `obs["full"].audio_waveform`. The demo randomizes playback volume and records separate clips for training (48) and evaluation (24).

Use a CraftGround checkout that includes PCM support from [PR #115](https://github.com/yhs0602/CraftGround/pull/115). Use `710b805` or a revision that includes it for 26.2 or 26.3. The locked CraftGround 2.9.1 package predates PCM capture. Set `CRAFTGROUND` to the absolute path of the PCM-enabled checkout and run from the benchmark checkout.

```bash
pixi run --locked env PYTHONPATH="$CRAFTGROUND/src:$PWD" \
  python -m experiments.pcm_tone_demo --mc-version 26.3 \
  --runtime "$CRAFTGROUND/minecraft/mc263" --device mps
```

Use `--device cuda` on a CUDA host with a working Minecraft display, or `--device cpu` for a CPU run. The script enables OpenAL loopback and prints training loss and held-out accuracy. Pass `--output path.json` to save those metrics. The demo exits with an error if the game sends no PCM or held-out accuracy is below 90%.

The [Minecraft 26.3 report](results/pcm_mc263.md) records training and PCM on/off FPS on Mac Studio and RTX 3060. The original Minecraft 1.21 runs below each recorded their own clips, trained locally with seed 0, and started at 12/24 correct before training.

| Machine | PyTorch device | Final training loss | Held-out accuracy |
| --- | --- | ---: | ---: |
| Mac Studio (Apple M3 Ultra) | `mps:0` | 0.00734 | 24/24 |
| Ubuntu 24.04 (GeForce RTX 3060) | `cuda:0` | 0.00733 | 24/24 |

#### Capture overhead and timing

[`experiments/pcm_capture_benchmark.py`](experiments/pcm_capture_benchmark.py) measures end-to-end `env.step()` throughput on a stationary 64×64 RAW/socket scene. It starts four fresh clients in capture-off, capture-on, capture-on, capture-off order. Each client warms up for 2,048 steps, then runs three timed blocks of 2,048 steps. The comparison includes mixing, serialization, transport and Python parsing, with no model training during timing. Each enabled observation adds 8,820 bytes of PCM plus metadata.

```bash
pixi run --locked env PYTHONPATH="$CRAFTGROUND/src:$PWD" \
  python -m experiments.pcm_capture_benchmark \
  --mc-version 26.3 --runtime "$CRAFTGROUND/minecraft/mc263" \
  --fps-only --output /tmp/pcm-benchmark.json
```

Use `--music` in place of `--fps-only` to play Pigstep during each timing block. Use `--audio-only` to record the pitch and streaming probe without timing throughput. The probe compares a Python-paced 20 steps/s run with an unrestricted run. Both produce 50 ms of audio per observation, so accelerated captures can be concatenated and played at 44.1 kHz on the game timeline.

Minecraft 1.21 median FPS across six timing blocks per capture mode.

| Machine | Workload | PCM off | PCM on | FPS change |
| --- | --- | ---: | ---: | ---: |
| Mac Studio (M3 Ultra) | No scripted audio | 647.3 | 634.7 | −2.0% |
| Mac Studio (M3 Ultra) | Pigstep | 649.1 | 606.2 | −6.6% |
| Ubuntu 24.04 (RTX 3060 host) | No scripted audio | 809.9 | 750.3 | −7.3% |
| Ubuntu 24.04 (RTX 3060 host) | Pigstep | 824.4 | 721.0 | −12.5% |

The paced and unrestricted probes ran at about 17 and 529 steps/s on the Mac and 20 and 363 steps/s on Linux. In both cases the world advanced one tick per observation. The same note at in-game pitch settings 0.5, 1 and 2 measured about 185, 370 and 740 Hz, with less than 0.01 Hz difference between the paced and unrestricted runs. The first four seconds of Pigstep had no quiet 50 ms blocks after onset, and the paced and unrestricted PCM waveforms had cosine similarity above 0.99999 on each host. These tests cover a stationary source and the beginning of one streamed track. They do not measure spatial rendering or event-to-observation latency under load.

### Headless Linux
Both simulators need a display that renders on the GPU. The conda GLEW in the CraftGround environment is a GLX build, so with an EGL-only GLFW it fails with `GLEW not initialized`. The checks on Ubuntu 24.04 used Xvfb with EGL builds of GLFW and GLEW (`-Dorg.lwjgl.glfw.libname=...` in `JAVA_TOOL_OPTIONS`, and `LD_PRELOAD` for GLEW). VirtualGL (below) is the other option; it was not re-checked with this version.

MineRL 0.4.4 is not part of the locked environments. The notes below are from the earlier measurements.

### MineRL 0.4.4 (exp_minerl044, on Ubuntu 18.04.6 LTS)
This may help solving issues such as https://github.com/minerllabs/minerl/issues/788.
- Use this table to get latest gcc version your OS supports: https://askubuntu.com/a/1163021/901082
- To solve MixinGradle issue, follow the steps as mentioned here: https://github.com/MineDojo/MineDojo/issues/113#issuecomment-1908997704
```bash
conda create -n exp_minerl044 python=3.11
conda activate exp_minerl044
conda install conda-forge::openjdk=8 
pip install setuptools==65.5.0 pip==21 wheel==0.38.0
pip install gym==0.19.0
pip install --upgrade pip
sudo add-apt-repository ppa:ubuntu-toolchain-r/test
sudo apt update
sudo apt install -y libxml2-dev libxslt1-dev gfortran libopenblas-dev software-properties-common
# Ensure you have the latest version of gcc:
# To check the version of gcc, run `gcc --version`
sudo apt-get install gcc-10 g++-10
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-10 120
sudo update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-10 120
OPENSSL_ROOT_DIR=$CONDA_PREFIX pip download --no-binary :all: minerl==0.4.4
tar -xvf minerl-0.4.4.tar.gz
cd minerl-0.4.4
# remove gym line from requirements.txt
pip install -r requirements.txt
# Edit minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle:L19 based on
# https://github.com/MineDojo/MineDojo/issues/113#issuecomment-1908997704
# classpath('MixinGradle-dcfaf61:MixinGradle:dcfaf61'){ // 0.6
# Add repository maven to the build.gradle
#         maven { url 'file:file:/absolute-path/to/that/repo's/parent' }
pip install .
pip install wandb tensorboard moviepy stable-baselines3
pip install --upgrade git+https://github.com/DLR-RM/stable-baselines3.git # To ensure correct video rendering
vglrun python experiments/minerl044_exp.py --image_width 64x64 --load simulation
```

## Results (CraftGround 2.9.1, 2026-12-02)
Ubuntu 24.04, RTX 3060, headless Xvfb with EGL, torch 2.11.0+cu128. Median FPS (min-max) over 5 seeds; every run is in [results/fps.csv](results/fps.csv). CraftGround 1.21 runs on different terrain, so only the 1.16.5 rows compare the same Minecraft version with MineRL. The `simulation` load does not record frames, unlike the Render loads in the earlier results below, so the two sets measure different workloads.

### Simulation

| Target | 64x64 | 640x360 |
| --- | --- | --- |
| MineRL 1.0 (1.16.5) | 131.7 (125-142) | 127.4 (119-136) |
| CraftGround 1.16.5 RAW | 262.5 (205-271) | 177.5 (75-201) |
| CraftGround 1.21 RAW | 236.1 (210-239) | 165.0 (133-174) |
| CraftGround 1.21 ZeroCopy | 219.6 (204-228) | 207.9 (195-227) |

### PPO (SB3; ZeroCopy uses `optimized_ppo`)

| Target | 64x64 | 640x360 |
| --- | --- | --- |
| MineRL 1.0 (1.16.5) | 73.9 (65-79) | 33.2 (31-34) |
| CraftGround 1.16.5 RAW | 154.8 (147-155) | 46.0 (29-46) |
| CraftGround 1.21 RAW | 118.0 (116-120) | 46.8 (47-47) |
| CraftGround 1.21 ZeroCopy | 114.7 (102-142) | 56.2 (51-57) |

### Reading these numbers
- **GPU clocks were not locked.** The driver's power management was left on, and the GPU often stayed in a low power state (P8/P5) during runs. In six extra 640x360 runs of CraftGround 1.16.5 (12,288 steps each), one reached 87 FPS and the other five 183-202 FPS; the slow one had the lowest average memory clock (728 MHz against 1101-2464 MHz). The same seed was fast in its other run. This is a correlation: clocks were not locked to confirm it. It is the likely reason for the wide ranges above.
- In one PPO run (CraftGround 1.16.5, 64x64, seed 2) the player died and stayed on the death screen for 24,461 of the 50,176 steps (`dead_steps`). The cause of death was not identified.
- Memory use was not measured.

## Earlier results (CraftGround 2.x before 2.9, Minecraft 1.21 vs MineRL)
The CUDA 9-seed table below is the one reported in the CraftGround paper ([IEEE Access, 2026](https://doi.org/10.1109/ACCESS.2026.3690228)). These results were measured with a different setup (machine, versions, loads, spawn positions and measurement code), so they are not directly comparable with the `results/fps.csv` rows above.

CUDA, 9 seeds: charts.
![64x64](images/64x64-middle9.png)
![640x360](images/640x360-middle9.png)


### Experiment Results (Frames Per Second, CUDA, 9 seeds)
Both used vglrun to run the experiments on headless server.

For PPO, used stable-baselines3 (SB3) and stable-baselines-jax (SBX). To mitigate the influence of extreme values, we applied outlier removal using the Interquartile Range (IQR) method. Data points below Q1 - 1.5 × IQR or above Q3 + 1.5 × IQR were excluded.

| Configuration           | Malmö      | CraftGround RAW | Speedup |
| ----------------------- | ---------- | --------------- | ------- |
| 64x64 Render            | 57.7 (0.7) | 160.7 (17.8)    | 2.79x   |
| 64x64 PPO Render(SB3)   | 44.7 (2.2) | 115.2 (23.7)    | 2.58x   |
| 64x64 PPO Render(SBX)   | 54.0 (0.0) | 125.0 (12.5)    | 2.31x   |
| 640x360 Render          | 55.9 (1.6) | 110.0 (8.8)     | 1.97x   |
| 640x360 PPO Render(SB3) | 30.0 (0.0) | 52.1 (2.3)      | 1.74x   |
| 640x360 PPO Render(SBX) | 33.8 (1.3) | 49.7 (4.1)      | 1.47x   |


### Experiment Results (Frames Per Second, CUDA, 2 - 9 seeds, not strict setting)
Both used vglrun to run the experiments on headless server.

For PPO, used stable-baselines3. For optimized version which uses tensor directly, we are planning to implement it in the future.
| Configuration            | Malmö | CraftGround RAW | CraftGround ZeroCopy | Speedup |
| ------------------------ | ----- | --------------- | -------------------- | ------- |
| 64x64 Simul              | 57    | 192             | 145                  | 3.36x   |
| 640x360 Simul            | 56    | 140             | 151                  | 2.7x    |
| 64x64 Render             | 58.2  | 279.8           | 155                  | 4.80x   |
| 640x360 Render           | 57.2  | 141.0           | 128                  | 2.47x   |
| 64x64 PPO                | 45    | 103             | 87                   | 2.29x   |
| 640x360 PPO              | 33    | 56.5            | 46                   | 1.71x   |
| 64x64 PPO Render         | 46.5  | 134.5           | 76                   | 2.89x   |
| 640x360 PPO Render       | 30.2  | 53.5            | 47                   | 1.77x   |
| 64x64 Render Optim       | *58.5 | *175            | ?                    |         |
| 640x360 Render Optim     | *55   | *115            | ?                    |         |
| 64x64 PPO Optim          | *45   | *103            | ?                    |         |
| 640x360 PPO Optim        | *33   | *56.5           | ?                    |         |
| 64x64 PPO Render Optim   | *44.5 | *102            | ?                    |         |
| 640x360 PPO Render Optim | *29.5 | *49             | ?                    |         |

* Since the optimized version is not implemented on Malmö and CraftGround RAW mode, the results are the same as the non-optimized version.

### Experiment Results (Frames Per Second, CUDA, SBX, 2-9 seeds)
| Configuration            | Malmö | CraftGround RAW | CraftGround ZeroCopy | Speedup |
| ------------------------ | ----- | --------------- | -------------------- | ------- |
| 64x64 PPO(CPU)           | 45.6  | 131.6           |                      | 2.89x   |
| 64x64 PPO(CUDA)          | 55    | 230.3           |                      | 4.19x   |
| 640x360 PPO(CPU)         | 19    | 23              |                      | 1.21x   |
| 640x360 PPO(CUDA)        | 34    | 53              |                      | 1.56x   |
| 64x64 PPO Render(CPU)    | 45.3  | 94              |                      | 2.08x   |
| 64x64 PPO Render(CUDA)   | 54.5  | 264.8           |                      | 4.86x   |
| 640x360 PPO Render(CPU)  | 18.5  | 23.5            |                      | 1.27x   |
| 640x360 PPO Render(CUDA) | 34.8  | 53.2            |                      | 1.53x   |


### Experiment Results (Frames Per Second, Apple M1 Pro, 2 seeds average)
| Configuration      | Malmö | CraftGround RAW | CraftGround ZeroCopy | Speedup |
| ------------------ | ----- | --------------- | -------------------- | ------- |
| 64x64 Simul        | -     | 138             | 133.5                |         |
| 640x360 Simul      |       | 90.5            | 117.5                |         |
| 64x64 Render       |       | 129             | 144                  |         |
| 640x360 Render     |       | 111.5           | 134.5                |         |
| 64x64 PPO          |       | 26              | 26                   |         |
| 640x360 PPO        |       | 13              | 13.5                 |         |
| 64x64 PPO Render   |       | 27.5            | 25                   |         |
| 640x360 PPO Render |       | 13              | 13.5                 |         |

### Experiment Results (Frames Per Second, Apple M1 Pro, SBX, 2 seeds average)
| Configuration                 | Malmö | CraftGround RAW | CraftGround ZeroCopy | Speedup |
| ----------------------------- | ----- | --------------- | -------------------- | ------- |
| 64x64 PPO(SBX, CPU)           |       | 133.5           | -                    |         |
| 64x64 PPO(SBX, MPS)           |       | 103             | -                    |         |
| 640x360 PPO (SBX, CPU)        |       | 12              | -                    |         |
| 640x360 PPO (SBX, MPS)        |       | 44              | -                    |         |
| 64x64 PPO Render (SBX, CPU)   |       | 147             | -                    |         |
| 64x64 PPO Render (SBX, MPS)   |       | 103             | -                    |         |
| 640x360 PPO Render (SBX, CPU) |       | 11.5            | -                    |         |
| 640x360 PPO Render (SBX, MPS) |       | 42.5            | -                    |         |


# TroubleShooting
## Installing MineRL 0.4.4
### Error because of MixinGradle
Edit minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle:L19 based on https://github.com/MineDojo/MineDojo/issues/113#issuecomment-1908997704
```gradle
classpath('MixinGradle-dcfaf61:MixinGradle:dcfaf61'){ // 0.6
```
Add repository maven to the build.gradle
```
maven { url 'file:file:/absolute-path/to/that/repo's/parent' }
```

### Hangs in installing build dependencies
```bash
pip install --upgrade pip
```

### OpenSSL error
Append `OPENSSL_ROOT_DIR=$CONDA_PREFIX` to the command if you are using conda. Otherwise, you can set the environment variable after installing openssl-dev.
```bash
OPENSSL_ROOT_DIR=$CONDA_PREFIX pip download --no-binary :all: minerl==0.4.4
```

### NumPy requires GCC >= 8.4, SciPy requires GCC >= 9.1
- Use this table to get latest gcc version your OS supports: https://askubuntu.com/a/1163021/901082

```bash
sudo add-apt-repository ppa:ubuntu-toolchain-r/test
sudo apt update
sudo apt install -y software-properties-common
sudo apt-get install gcc-10 g++-10
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-10 120
sudo update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-10 120
```

### gfortran not found
```bash
sudo apt install gfortran
```

### OpenBLAS not found
```bash
sudo apt install libopenblas-dev
```


## Installing MineRL 1.0.0
Ensure you have the correct version of JDK. MineRL 1.0.0 requires JDK 8.
```bash
conda install conda-forge::openjdk=8
```
or 
```bash
sudo apt install openjdk-8-jdk
```
or 
```bash
jenv local 1.8
```
You can get the JDK 8 from various sources such as:
- https://www.azul.com/downloads/?version=java-8-lts&package=jdk#zulu

## Installing Craftground
Ensure you have the latest version of cmake. Currently the apt repository has cmake 3.10.2, which is not enough for Craftground. To install the latest version of cmake, you should use pip or conda to install it.
```bash
conda install cmake
```
or 
```bash
pip install --upgrade cmake
```


## Malmö, MineRL, and CraftGround is not using GPU on CUDA devices
You should install VirtualGL and run the experiments. Take a look at this MineRL documentation:

- https://minerl.readthedocs.io/en/latest/notes/performance-tips.html#faster-alternative-to-xvfb

Also you can check this guide:

- https://yhs0602.github.io/CraftGround/headless.html

```bash
echo $WAYLAND_DISPLAY
echo $XDG_SESSION_TYPE
ps aux | grep -E ’weston|sway’
sudo apt install virtualgl
wget https://sourceforge.net/projects/virtualgl/files/3.1/virtualgl_3.1_amd64.
deb/download
mv download vgl3.1.deb
sudo dpkg -i vgl3.1.deb
sudo vglserver_config
# During configuration, select the option to install both GLX and EGL and adjust device permissions as required
# In case you meed the following error, run the following command
# modprobe: FATAL: Module nvidia_drm is in use. You must execute modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia’ with the display manager stopped in order for the new device permission settings to become effective.
sudo systemctl stop gdm
sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia
# If you meet modprobe: FATAL: Module nvidia_drm is in use.
sudo lsof /dev/nvidia*
pkill <pid>
# Restart the display manager
sudo modprobe nvidia_uvm nvidia_drm nvidia_modeset nvidia
sudo systemctl restart gdm
# Install Xvfb
sudo apt install xvfb
Xvfb :2 -screen 0 1024x768x24 +extension GLX -ac +extension RENDER & 
export DISPLAY=:2
VGL_DISPLAY=:0 vglrun /opt/VirtualGL/bin/glxspheres64
sudo nvidia-xconfig --query-gpu-info
sudo nvidia-xconfig -a --allow-empty-initial-configuration \
--use-display-device=None --virtual=1920x1200 \
--busid PCI:<BusID>
sudo systemctl restart gdm
VGL_DISPLAY=:0 vglrun /opt/VirtualGL/bin/glxspheres64
# OpenGL Renderer: NVIDIA GeForce RTX 3090/PCIe/SSE2.
```


## Running Craftground
### FileExistsError
```
FileExistsError: Socket file /tmp/minecraftrl_8001.sock already exists. Please choose another port.
```
Then
```bash
rm /tmp/minecraftrl_8001.sock 
```
### Zombie Minecraft process
```bash
jps -l # find the pid of something like DevLaunchInjector.Main
kill -9 <pid>
```

# Setup on windows
Note: you may need to enable long file path due to windows limitation. You can enable it by editing registry as mentioned [here](https://docs.python.org/3/using/windows.html#removing-the-max-path-limitation)

> In the latest versions of Windows, this limitation can be expanded to approximately 32,000 characters. Your administrator will need to activate the “Enable Win32 long paths” group policy, or set LongPathsEnabled to 1 in the registry key HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem.

The following command does.
```cmd
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```


```ps
conda create -n exp_craftground python=3.11
conda activate exp_craftground
conda install conda-forge::openjdk=21 conda-forge::cmake conda-forge::glew conda-forge::libpng conda-forge::libzlib conda-forge::libopengl conda-forge::libflite
pip install craftground
pip install wandb tensorboard moviepy
pip install --upgrade git+https://github.com/DLR-RM/stable-baselines3.git # To ensure correct video rendering
# Test SBX, install JAX and Jaxlib
pip install jax jaxlib sbx
# On other systems, to use cuda backend
pip install jaxlib
pip install git+https://github.com/yhs0602/sbx-gpu
$env:PYTHONPATH = "."
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load simulation
```


# License
This repository is basically licensed under the MIT License. However, the following files follows the original license of [stable-baselines3](https://github.com/DLR-RM/stable-baselines3/), which is [MIT License](https://github.com/DLR-RM/stable-baselines3/blob/master/LICENSE):
- experiments/tensor_optimized/async_vec_video_recorder.py
- experiments/tensor_optimized/async_video_recorder.py
- experiments/optim_dummy_vec_env.py

We copied and modified a bit to make it work with tensor observation directly.