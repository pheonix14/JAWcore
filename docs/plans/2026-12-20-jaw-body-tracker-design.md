# JAW Body Tracker (Phase 1) Design

Date: 2026-12-20. Status: approved by the user ("build it") on 2026-12-20.

## Intent
Build `JAW`, a standalone native Windows C++17 desktop application that tracks the user's full body in real time via webcam, displays the live webcam feed with a skeleton overlay and detected motion state on screen, classifies actions such as walking and running in place so a character sprite can also translate/move in Unreal Engine, and streams clean, low-latency UDP tracking packets ready for Phase 2's Unreal Engine 5.8 Live Link interpreter.

## Goals, Non-Goals, Anti-Goals
- **Goals (Phase 1):**
  - 100% native Windows C++17 desktop GUI application (no web app, no Electron, no browser UI, no Python runtime).
  - Embedded custom Windows icon (`assets/jaw.ico`) created from the user's uploaded image ("i was created to create.").
  - Zero emojis anywhere in UI, logs, code, comments, or documentation.
  - Real-time webcam capture (`ACER HD User Facing` or selectable camera index) with on-screen 2D skeleton overlay color-coded by joint confidence, FPS/latency telemetry, action state readout, speed meter, and UDP packet counter.
  - Two-stage MediaPipe BlazePose ONNX inference (`person_detection_mediapipe_2023mar.onnx` + `pose_estimation_mediapipe_2023mar.onnx`) with ROI tracking-by-landmarks between frames and ONNX Runtime DirectML GPU acceleration (automatic CPU fallback).
  - Smart pose pipeline: confidence gating, One-Euro temporal smoothing, standing-neutral pose calibration, Unreal-friendly local bone quaternions (15 core bones matching UE5 Mannequin hierarchy concepts), and smart gait/action classification (`Idle`, `Walk`, `Run`, `Crouch`, `Jump`) with normalized movement speed (`0.0` to `1.0`) and torso yaw/lean.
  - Versioned fixed-layout binary UDP signal stream (`127.0.0.1:11236`, configurable) plus optional JSON debug line output and an offline loopback receiver CLI test tool (`jaw_monitor.exe`) to inspect live signals before Phase 2.
- **Non-Goals (Phase 1):**
  - Unreal Engine 5.8 `JAWLiveLink` C++ plugin and Third Person Mannequin / custom character retargeting (deferred to Phase 2 by user decision).
  - Individual finger tracking, facial expression blendshapes, multi-camera fusion, or multi-person simultaneous tracking.
- **Anti-Goals:**
  - Shipping a web app / Electron shell or requiring a Python runtime to run `JAW`.
  - Using emojis anywhere in the application UI, output, or docs.
  - Allowing noisy/low-confidence webcam detections to violently snap limbs or send NaN/Inf values over UDP.
  - Consuming excessive disk space on `C:\` (keep large portable toolchain downloads on `E:\` where 105+ GB is free).

## Constraints
- **Platform:** Windows 11 AMD64 (`C:\Users\Roset\Desktop\JAW`).
- **Disk space (verified 2026-12-20):** `C:\` has 19.2 GB free; `E:\` has 105.3 GB free; `F:\` has 152.5 GB free. Portable C++ toolchain lives at `E:\toolchains\llvm-mingw`.
- **Compiler toolchain:** No Visual Studio / MSVC was installed on 2026-12-20. Phase 1 compiles and verifies natively using portable `llvm-mingw` (`20261215`, UCRT x86_64, `clang++` + `llvm-windres`) with pure Win32 + Media Foundation + Winsock2 + ONNX Runtime C API (`onnxruntime_c_api.h`, C ABI compatible with both MinGW/Clang and MSVC). CMakeLists.txt also remains compatible with MSVC (VS 2022 `17.14` + Windows 11 SDK `10.0.22621.0`, per `E:\UE_5.8\Engine\Config\Windows\Windows_SDK.json`) for Phase 2 UE 5.8 plugin development.
- **Capture backend:** Windows Media Foundation (`IMFSourceReader`) replaces `E:\UE_5.8`'s bundled `opencv_world455.dll` because inspection of `E:\UE_5.8\Engine\Plugins\Runtime\OpenCV\Source\ThirdParty\OpenCV\cmake_options.txt` showed it is a stripped UE-internal MSVC-ABI build (`WITH_WIN32UI=false`, `WITH_JPEG=false`, 40.8 MB). Media Foundation is built into Windows, zero extra DLLs, and compiles cleanly under both `llvm-mingw` and MSVC.
- **No external runtime dependencies beyond:** `onnxruntime.dll` (and `DirectML.dll` when DirectML GPU EP is active) copied next to `jaw.exe`, plus the two Apache-2.0 ONNX models in `models/`.

## Approach
Chosen: **Approach A (Phase 1 slice)** — Native C++17 Win32 desktop tracker with ONNX Runtime (DirectML + CPU fallback), MediaPipe BlazePose 33-landmark 3D pipeline, smart One-Euro + bone solver + gait detector, real-time on-screen preview, and versioned binary UDP output (`127.0.0.1:11236`). Phase 2 will add the UE 5.8 `ILiveLinkSource` C++ plugin consuming this exact packet format.

Rejected for Phase 1:
- **Bundled UE 5.8 OpenCV 4.5.5:** Stripped UE build (`WITH_WIN32UI=false`, MSVC-only ABI, 40.8 MB DLL).
- **OSC plugin (Approach B):** Weaker long-term UE5 Live Link integration for retargeting custom characters later.
- **UnrealLiveLinkCInterface (Approach C):** Requires building against full Unreal Engine source code from GitHub.
- **MediaPipe4U / FreeMoCap:** Proprietary expiring license or AGPL Python/TypeScript app instead of owned native C++.

## Design

### Directory Layout
```
C:\Users\Roset\Desktop\JAW\
  CMakeLists.txt
  .gitignore
  .gitattributes
  README.md
  assets/
    jaw_icon_source.png
    jaw.ico
    jaw.rc
  docs/plans/
    2026-12-20-jaw-body-tracker-design.md
    2026-12-20-jaw-body-tracker.md
  models/                        (gitignored, fetched by scripts/setup.ps1)
    person_detection_mediapipe_2023mar.onnx
    pose_estimation_mediapipe_2023mar.onnx
  third_party/                   (gitignored, fetched by scripts/setup.ps1)
    onnxruntime/
  scripts/
    setup.ps1
    make_icon.py
    install-vs-buildtools.ps1    (optional helper for Phase 2 UE 5.8 C++ plugin)
  src/
    core/                        (platform-independent C++17 library: jaw_core)
      math_types.hpp
      pose_types.hpp
      one_euro_filter.hpp / .cpp
      mediapipe_decode.hpp / .cpp
      bone_solver.hpp / .cpp
      gait_detector.hpp / .cpp
      udp_protocol.hpp / .cpp
      signal_sender.hpp / .cpp
      image_ops.hpp / .cpp
    engine/                      (ONNX Runtime C API wrapper + Media Foundation camera)
      onnx_pose_engine.hpp / .cpp
      camera_mf.hpp / .cpp
      tracking_pipeline.hpp / .cpp
    app/                         (Win32 native GUI + real-time renderer)
      renderer_gdi.hpp / .cpp
      main_win32.cpp
      monitor_main.cpp           (CLI UDP signal inspector for Phase 1 verification)
  tests/
    test_framework.hpp
    test_core.cpp
```

### Data Flow
1. `CameraMF` captures BGRA/BGR24/RGB32/NV12/YUY2 frames from the selected webcam into a tightly packed RGB24 buffer (mirrored preview option supported; bone coordinates remain anatomically consistent).
2. `OnnxPoseEngine` executes `person_detection_mediapipe_2023mar.onnx` (224x224) when acquiring a person or after tracking loss (`confidence < 0.50`), otherwise computes the rotated square ROI from the previous frame's mid-hip and head/shoulder landmarks (tracking-by-landmarks). It runs `pose_estimation_mediapipe_2023mar.onnx` (256x256) to produce 33 screen landmarks (`x, y, z, visibility, presence`), 33 metric 3D world landmarks (`x, y, z` relative to hip midpoint), and pose confidence.
3. `jaw_core` pipeline:
   - Confidence gating holds low-visibility joints (`visibility < 0.45`) smoothly instead of snapping.
   - `OneEuroFilter3D` smooths all 33 world landmarks and 2D screen points adaptively (`min_cutoff=1.2`, `beta=0.04` defaults, tunable).
   - `BoneSolver` converts MediaPipe right-handed Y-down 3D world landmarks to Unreal Engine left-handed Z-up convention (`X = -z_mp`, `Y = x_mp`, `Z = -y_mp`) and computes 15 local bone quaternions relative to the optional 2-second neutral standing calibration.
   - `GaitDetector` inspects hip height delta, alternating knee vertical velocity, ankle cadence, and arm-swing velocity over a sliding window to classify `Idle`, `Walk`, `Run`, `Crouch`, or `Jump`, returning normalized `speed` (`0.0` to `1.0`), `cadence_hz`, `torso_lean_deg`, and `facing_yaw_deg`.
4. `UdpProtocol` packs a fixed-size, little-endian, versioned binary `JawPosePacketV1` (magic `0x4A415731` "JAW1", version `1`, packet sequence, timestamp microseconds, tracking confidence, action state, speed, cadence, yaw, lean, 15 bone quaternions, 33 world landmarks, CRC32/checksum) and sends it via non-blocking Winsock2 UDP to `127.0.0.1:11236`. Optional JSON packet logging can be toggled for debugging.
5. `MainWin32` + `RendererGDI` displays the live video frame, color-coded 2D skeleton lines/joints (green >= 0.7, amber 0.45-0.7, red < 0.45), bounding ROI box, action badge, movement speed bar, FPS/inference ms, packet rate, and native controls (Start/Stop, Camera dropdown, Mirror toggle, Calibrate Neutral, Debug JSON toggle, UDP Host/Port).

### Error Handling
- Missing camera or camera busy: displays status banner in UI without crashing; retry button / Start button works cleanly.
- Missing ONNX models or DLLs: clear Win32 status message with exact missing path and instruction to run `scripts/setup.ps1`.
- DirectML initialization failure: logs warning and transparently falls back to ONNX Runtime CPU execution provider.
- Non-finite (`NaN`/`Inf`) landmark values: rejected/clamped before entering filters, bone solver, or UDP packets.
- UDP send failure or unreachable listener: UDP is connectionless; counters track sent/dropped bytes without stalling capture.
- Corrupt/truncated/bad-magic/bad-checksum UDP packets: rejected cleanly by `decode_packet()`.

### Testing Strategy
- `jaw_tests.exe` built and executed via CMake/CTest (test-first RED -> GREEN):
  - Math types (`Vec3`, `Quat` normalization, `quat_from_two_vectors`, coordinate conversion).
  - `OneEuroFilter` smoothing (suppresses high-frequency jitter while tracking step changes with low lag; ignores non-finite input).
  - `mediapipe_decode`: SSD anchor generation count, sigmoid stability on extreme logits (`-1000`, `+1000`), ROI crop/rotation/de-rotation round-trip, NMS suppression.
  - `image_ops`: RGB bilinear resize, letterbox pad bias, affine warp crop with out-of-bounds zero padding.
  - `BoneSolver`: neutral standing pose -> identity/near-identity rotations, raised right arm -> expected Unreal axis pitch/roll delta, calibration baseline removal, NaN rejection.
  - `GaitDetector`: synthetic idle, walk, run-in-place, crouch, and jump landmark sequences classify into exact expected `ActionState` values and monotonic `speed` (`run > walk > idle`).
  - `UdpProtocol`: exact `JawPosePacketV1` round-trip encode/decode, bad magic/version/length/checksum rejection, loopback real Winsock2 UDP send/receive test.
- Live smoke verification:
  - Run `jaw_tests.exe` via `ctest`.
  - Run `jaw.exe --self-test-models` (or CLI probe) verifying real `person_detection` + `pose_estimation` ONNX models load and execute inference through `OnnxPoseEngine` (reporting EP used + latency).
  - Verify `jaw.exe` embeds `assets/jaw.ico` resource and launches cleanly on Windows.

## Specification

### Inputs
| Input | Type | Required | Constraints | Default |
|---|---|---|---|---|
| Webcam stream | Media Foundation video device | For live mode | Device index >= 0; falls back gracefully if unavailable | Index 0 (`ACER HD User Facing`) |
| Person detection model | ONNX file | Yes | `models/person_detection_mediapipe_2023mar.onnx` | Relative to exe / repo root |
| Pose estimation model | ONNX file | Yes | `models/pose_estimation_mediapipe_2023mar.onnx` | Relative to exe / repo root |
| UDP target | IPv4 host + port | Yes | Valid IPv4, port 1..65535 | `127.0.0.1:11236` |
| Calibrate Neutral | UI button | No | Captures 1.5s average when confidence >= 0.5 | Uncalibrated identity |

### Outputs
| Case | Result | Shape |
|---|---|---|
| Valid tracked frame | Binary UDP packet + UI frame render | `JawPosePacketV1` (`magic='JAW1'`, `version=1`, fixed size, CRC32) |
| No person detected | Packet with `tracking_valid=0`, `action=Idle`, `speed=0` | Same fixed struct; UI displays `Searching for person...` |
| Invalid/corrupt packet received | Decoder returns `false` without throwing | Zero undefined behavior |
| Camera/model missing | UI status error text, exit cleanly on close | No crash, no silent hang |

### Edge Cases
| Case | Input | Expected behaviour |
|---|---|---|
| Extreme logit | `sigmoid(-1000.0f)`, `sigmoid(1000.0f)` | Returns finite `0.0f` / `1.0f`, never NaN |
| NaN landmark | Landmark containing `NaN` or `Inf` | Rejected/held to previous safe value; packet stays finite |
| Zero-length bone | Parent and child landmark identical | Returns identity quaternion, never NaN |
| Truncated / bad-checksum UDP | Packet shorter than header or flipped byte | `decode_packet` returns `false` |
| Low-visibility joint | `visibility < 0.45` | Holds damped last-good joint and renders red indicator |
| ROI outside image | Person near edge of frame | Affine crop zero-pads out-of-bounds pixels cleanly |

### Acceptance Criteria
- [ ] `C:\Users\Roset\Desktop\JAW` builds cleanly with zero errors into `jaw.exe`, `jaw_monitor.exe`, and `jaw_tests.exe`.
- [ ] `jaw.exe` is a native Win32 C++17 GUI executable (no web app, no emojis) with `assets/jaw.ico` embedded as its executable and window icon.
- [ ] All unit tests in `jaw_tests.exe` pass, covering math, One-Euro filter, MediaPipe decode + anchors + NMS, image ops, bone solver + calibration, gait detector (`Idle`/`Walk`/`Run`/`Crouch`/`Jump`), and binary UDP protocol round-trip + corruption rejection + localhost socket loopback.
- [ ] Real ONNX models (`person_detection_mediapipe_2023mar.onnx` and `pose_estimation_mediapipe_2023mar.onnx`) load and run successfully via ONNX Runtime C API with DirectML GPU acceleration (or clean CPU fallback).
- [ ] `jaw.exe` renders live camera frames with confidence-colored skeleton overlay, action state, speed bar, FPS/latency telemetry, and UDP packet rate, and sends `JawPosePacketV1` packets verified by `jaw_monitor.exe`.

### Out of Scope
- UE 5.8 `JAWLiveLink` plugin and Third Person Mannequin retargeting (Phase 2).
- Custom character FBX / MetaHuman retargeting.
- Fingers, face blendshapes, audio, multi-person, and multi-camera tracking.

## Decisions
- User chose native **C++** (no web app, no emojis), `C:\Users\Roset\Desktop\JAW`, uploaded image as app icon, and splitting Phase 1 (`JAW` tracker + signals) from Phase 2 (Unreal Engine 5.8 interpreter).
- **Agent's call:** Use Windows Media Foundation (`IMFSourceReader`) instead of UE 5.8's stripped `opencv_world455.dll` (`WITH_WIN32UI=false`, `WITH_JPEG=false`, MSVC-only ABI).
- **Agent's call:** Install portable `llvm-mingw` (`20261215`, UCRT x86_64) at `E:\toolchains\llvm-mingw` to keep `C:\` free (19.2 GB free on `C:\` vs 105.3 GB free on `E:\`) and avoid requiring admin UAC to build and test Phase 1 right now; keep `CMakeLists.txt` MSVC-compatible and include `scripts/install-vs-buildtools.ps1` for Phase 2 UE 5.8 builds.
- **Agent's call:** Use `Microsoft.ML.OnnxRuntime.DirectML` `1.24.4` + `Microsoft.AI.DirectML` `1.15.4` (pure C ABI DLLs) with automatic CPU fallback so GPU acceleration works across NVIDIA/Intel DX12 GPUs without requiring a 440 MB CUDA download.
- **Agent's call:** Use a fixed-size little-endian `JawPosePacketV1` struct with CRC32 so Phase 2's UE 5.8 `ILiveLinkSource` can parse frames in O(1) with zero heap allocation.

## Sources
- `opencv/opencv_zoo` MediaPipe Pose (Apache-2.0, checked 2026-12-20): https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe
- `opencv/opencv_zoo` MediaPipe Person Detection (Apache-2.0, checked 2026-12-20): https://github.com/opencv/opencv_zoo/tree/main/models/person_detection_mediapipe
- `microsoft/onnxruntime` v1.32.0 (MIT, checked 2026-12-20): https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0
- `Microsoft.ML.OnnxRuntime.DirectML` NuGet `1.24.4` + `Microsoft.AI.DirectML` `1.15.4` (checked 2026-12-20): https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/index.json
- `mstorsjo/llvm-mingw` `20261215` (checked 2026-12-20): https://github.com/mstorsjo/llvm-mingw/releases/tag/20261215
- UE 5.8 Windows SDK requirements (checked 2026-12-20): `E:\UE_5.8\Engine\Config\Windows\Windows_SDK.json`
- UE 5.8 OpenCV build options (checked 2026-12-20): `E:\UE_5.8\Engine\Plugins\Runtime\OpenCV\Source\ThirdParty\OpenCV\cmake_options.txt`
