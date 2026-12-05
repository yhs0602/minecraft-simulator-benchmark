# Minecraft 26.3 PCM capture profile

Measured on 2026-12-05 on Mac Studio (M3 Ultra, macOS) and the RTX 3060 worker (Ubuntu), using the [same 64×64 RAW/OpenGL scene and local socket transport](pcm_mc263.md). The instrumented checkout was based on CraftGround `710b805`.

## Findings

**OpenAL rendering is the largest directly measured cost added by PCM.** On the render thread, rendering one 50 ms stereo block took 60–69 µs without scripted sound and 86–100 µs with Pigstep. Rendering and discarding the PCM produced similar OpenAL timings. [Capture implementation](https://github.com/yhs0602/CraftGround/blob/710b80506183fbce951021925b82ba88e420c975/shared-java/src/audio/kotlin/com/kyhsgeekcode/minecraftenv/AudioLoopbackCapturer.kt#L71-L96)

Times below are microseconds per observation in full-capture mode.

| Host | Scene | Entire Python step | RGB readback | End of tick to present hook | OpenAL render | PCM packing | JVM frame encoding | JVM socket write | Python body receive | Python protobuf parse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac Studio | No scripted sound | 2,065 | 1,023 | 420 | 59.5 | 0.7 | 8.8 | 41.9 | 33.6 | 7.1 |
| Mac Studio | Pigstep | 2,083 | 1,022 | 413 | 85.5 | 1.2 | 7.5 | 40.1 | 32.4 | 6.6 |
| RTX 3060 worker | No scripted sound | 1,360 | 433 | 444 | 69.1 | 0.6 | 8.9 | 8.6 | 8.1 | 3.9 |
| RTX 3060 worker | Pigstep | 1,426 | 452 | 454 | 100.0 | 0.9 | 9.0 | 8.7 | 9.4 | 4.8 |

**The extra payload has a smaller cost.** The regular protobuf observation was 13,294 bytes in this scene. Adding the PCM field brought it to 22,135 bytes, an increase of 8,841 bytes including metadata. Comparing mix-only and full capture in the same clients, the JVM socket write grew by 9–14 µs on the Mac and about 1–2 µs on Linux. The extra serialization and Python protobuf parsing each cost a few microseconds. The zero-filled PCM control showed a similar pattern. The single-buffer prototype trimmed about 2–4 µs from median JVM encoding, while whole-step timings varied between repeats. [Socket writer](https://github.com/yhs0602/CraftGround/blob/710b80506183fbce951021925b82ba88e420c975/shared-java/src/main/kotlin/com/kyhsgeekcode/minecraftenv/MessageIO.kt#L158-L174)

**The largest overall step costs were graphical readback and work before the present hook.** RGB readback alone took roughly 1.02 ms on the Mac and 0.43–0.45 ms on Linux. The Linux readback span also changed across capture modes, so the full end-to-end FPS difference includes variation in other stages. The per-stage measurements are most useful for identifying the cost added directly by the audio path.

## Method

Each host ran four fresh clients with loopback off/on/on/off. Within each client the driver alternated the available modes, with separate blocks after stopping sounds and with Pigstep playing. The music blocks checked the captured signal before and after measurement. Each host completed 40 blocks of 1,024 steps after per-client warm-up.

| Mode | OpenAL loopback | Observation payload |
| --- | --- | --- |
| Off | Off | Regular fields |
| Bytes only | Off | Regular fields plus a zero-filled PCM field of the same size |
| Mix only | On | Regular fields. PCM is rendered and packed, then discarded |
| Full capture | On | Regular fields plus captured PCM using the existing socket writer |
| Single-buffer prototype | On | Same captured PCM, serialized directly into the framed socket buffer |

The JVM records wall time for the period from the end-of-level-tick callback to the present hook, RGB readback, observation assembly, the OpenAL render call and error check, PCM packing, socket frame encoding, and socket write. Python separately measures the wait for the response header, body receipt, and protobuf parsing. The header wait includes work done by Minecraft. Socket read and write may overlap between the processes. Reported phase times are medians of the mean per step from four blocks in each mode and workload.

[Timing blocks and raw measurements](pcm_mc263_profile.csv)
