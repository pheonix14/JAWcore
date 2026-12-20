# JAW Body Tracker (Phase 1) Implementation Plan

> For the executing agent: use godmode:inline-execution to run this plan task by task. Steps use checkboxes for tracking.

**Goal:** Build and verify `JAW` (`C:\Users\Roset\Desktop\JAW`), a native Windows C++17 real-time webcam full-body tracking app with embedded `.ico` icon, smart gait/running detection, on-screen skeleton visualization, and binary UDP signal streaming.
**Design:** `docs/plans/2026-12-20-jaw-body-tracker-design.md`
**Architecture:** Pure C++17 `jaw_core` library (math, One-Euro filter, MediaPipe decode, image ops, bone solver, gait detector, UDP protocol) paired with `jaw_engine` (ONNX Runtime C API with DirectML + CPU fallback, Windows Media Foundation webcam capture, threaded pipeline) and `jaw_app` (Win32 GUI + GDI skeleton/HUD renderer + `jaw_monitor` CLI UDP inspector).
**Stack:** C++17, CMake 4.4.3, `llvm-mingw` 20261215 (UCRT x86_64, MSVC-compatible CMake), Win32 API, Windows Media Foundation, Winsock2, `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 + `Microsoft.AI.DirectML` 1.15.4, `opencv_zoo` MediaPipe ONNX models (`2023mar`).

## Global Constraints
- 100% native Windows desktop app in C++17; zero web UI, zero Electron, zero Python runtime dependency.
- Zero emojis anywhere in UI, logs, source code, comments, commit messages, or docs.
- Embedded custom app icon `assets/jaw.ico` created from the uploaded "i was created to create." PNG.
- Portable toolchain stored at `E:\toolchains\llvm-mingw` (keeps `C:\` free space safe).
- Strict compiler warnings (`-Wall -Wextra` on Clang/GCC, `/W4` on MSVC).
- Never emit NaN/Inf values in bone rotations or UDP packets.
- Every task follows test-first (RED -> GREEN -> REFACTOR) where logic is testable.

## Review Focus
1. Non-finite (`NaN`/`Inf`) landmarks entering filter, bone solver, or gait detector must never propagate into UDP packets.
2. Person bounding box partially outside webcam edges must zero-pad cleanly without out-of-bounds memory access.
3. Extreme logits in sigmoid decoding (`-1000`, `+1000`) must stay finite `[0, 1]`.
4. Corrupted, truncated, wrong-magic, or wrong-version UDP packets must be rejected by `decode_packet()` without undefined behavior.
5. `camera_mf` / `onnx_pose_engine` failures (no camera, missing models, DirectML init failure) must fall back cleanly or report actionable UI status without crashing.

## Sources
- `opencv/opencv_zoo` `mp_persondet.py` and `mp_pose.py` (Apache-2.0, fetched 2026-12-20): https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe
- `Microsoft.ML.OnnxRuntime.DirectML` `1.24.4` + `Microsoft.AI.DirectML` `1.15.4` (fetched 2026-12-20): https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg
- `mstorsjo/llvm-mingw` `20261215` (fetched 2026-12-20): https://github.com/mstorsjo/llvm-mingw/releases/tag/20261215

## File Map
| File | Action | Responsibility |
|---|---|---|
| `.gitignore`, `.gitattributes`, `CMakeLists.txt` | Create | Repo hygiene and cross-compiler (Clang/MSVC) build configuration |
| `scripts/setup.ps1`, `scripts/make_icon.py`, `scripts/install-vs-buildtools.ps1` | Create | Fetch ORT DirectML + DirectML + ONNX models; convert PNG to multi-size `.ico`; optional Phase 2 VS helper |
| `assets/jaw_icon_source.png`, `assets/jaw.ico`, `assets/jaw.rc` | Create | Custom Windows icon resource embedded in `jaw.exe` |
| `src/core/math_types.hpp`, `src/core/pose_types.hpp` | Create | `Vec2`, `Vec3`, `Quat`, MediaPipe 33-landmark indices, UE bone IDs, `ActionState`, `PoseFrame` |
| `src/core/one_euro_filter.hpp`, `src/core/one_euro_filter.cpp` | Create | Adaptive jitter-free temporal filter for scalars and `Vec3` |
| `src/core/image_ops.hpp`, `src/core/image_ops.cpp` | Create | RGB24 letterbox resize, bilinear warp-affine crop with rotation and zero padding |
| `src/core/mediapipe_decode.hpp`, `src/core/mediapipe_decode.cpp` | Create | Exact BlazePose SSD anchors, safe sigmoid, NMS, ROI computation, 33-landmark & world-landmark de-rotation |
| `src/core/bone_solver.hpp`, `src/core/bone_solver.cpp` | Create | Coordinate conversion (MP -> UE left-handed Z-up), neutral standing calibration, 15-bone quaternion solver |
| `src/core/gait_detector.hpp`, `src/core/gait_detector.cpp` | Create | Sliding-window classification for `Idle`, `Walk`, `Run`, `Crouch`, `Jump`, normalized speed, cadence, lean, yaw |
| `src/core/udp_protocol.hpp`, `src/core/udp_protocol.cpp` | Create | Little-endian `JawPosePacketV1` codec with CRC32 and JSON debug formatter |
| `src/core/signal_sender.hpp`, `src/core/signal_sender.cpp` | Create | Winsock2 non-blocking UDP sender and loopback test receiver helper |
| `src/engine/onnx_pose_engine.hpp`, `src/engine/onnx_pose_engine.cpp` | Create | ONNX Runtime C API wrapper (DirectML GPU EP + CPU fallback), automatic tensor shape/layout inspection |
| `src/engine/camera_mf.hpp`, `src/engine/camera_mf.cpp` | Create | Windows Media Foundation camera enumeration and live RGB24 capture |
| `src/engine/tracking_pipeline.hpp`, `src/engine/tracking_pipeline.cpp` | Create | Background capture + tracking thread producing thread-safe UI snapshots and streaming UDP packets |
| `src/app/renderer_gdi.hpp`, `src/app/renderer_gdi.cpp` | Create | Native GDI video renderer with confidence-colored skeleton overlay, ROI box, action badge, speed meter, HUD |
| `src/app/main_win32.cpp` | Create | Win32 GUI window, native controls, embedded icon, `--self-test-models` CLI flag |
| `src/app/monitor_main.cpp` | Create | CLI UDP receiver (`jaw_monitor.exe`) for real-time signal inspection |
| `tests/test_framework.hpp`, `tests/test_core.cpp` | Create | Minimal dependency-free C++17 test runner covering all `jaw_core` and loopback UDP checks |
| `README.md` | Create | Build, setup, run, test, and Phase 2 protocol docs |

### Task 1: Environment, Portable Toolchain, Assets, and Models
- [ ] Copy uploaded PNG to `assets/jaw_icon_source.png`, generate multi-size square `assets/jaw.ico` via `scripts/make_icon.py` without distorting aspect ratio.
- [ ] Install `llvm-mingw` `20261215` (UCRT x86_64) into `E:\toolchains\llvm-mingw` (keeps `C:\` untouched).
- [ ] Fetch `Microsoft.ML.OnnxRuntime.DirectML` `1.24.4`, `Microsoft.AI.DirectML` `1.15.4`, `person_detection_mediapipe_2023mar.onnx`, and `pose_estimation_mediapipe_2023mar.onnx` via `scripts/setup.ps1` into gitignored `third_party/` and `models/`.
- [ ] Inspect exact ONNX input/output tensor names, dtypes, and shapes using Python so `onnx_pose_engine.cpp` matches the models verbatim.
- [ ] Commit bootstrap files (`.gitignore`, `.gitattributes`, `assets/`, `scripts/`, `docs/`).

### Task 2: `jaw_core` Math, One-Euro Filter, and Image Ops (Test-First)
- **Covers:** non-finite clamping, adaptive jitter smoothing, affine crop edge padding.
- [ ] Write failing unit tests in `tests/test_core.cpp` for `math_types`, `OneEuroFilter`, and `image_ops`.
- [ ] Configure `CMakeLists.txt` with `jaw_core` and `jaw_tests`; run build and confirm RED failure.
- [ ] Implement `math_types.hpp`, `pose_types.hpp`, `one_euro_filter.*`, `image_ops.*`.
- [ ] Build and run `jaw_tests.exe`; confirm GREEN. Commit.

### Task 3: MediaPipe BlazePose Decoding, Bone Solver, and Gait Detector (Test-First)
- **Covers:** SSD anchor decoding, safe sigmoid, NMS, ROI rotation/de-rotation, UE coordinate conversion, neutral calibration, `Idle`/`Walk`/`Run`/`Crouch`/`Jump` detection.
- [ ] Write failing unit tests covering extreme logits, anchor count, NMS, de-rotation round-trip, neutral pose identity, raised-arm rotation, NaN landmark rejection, and synthetic idle/walk/run/crouch/jump gait sequences.
- [ ] Run and confirm RED failure.
- [ ] Implement `mediapipe_decode.*`, `bone_solver.*`, `gait_detector.*`.
- [ ] Build and run `jaw_tests.exe`; confirm GREEN. Commit.

### Task 4: Binary UDP Protocol (`JawPosePacketV1`), JSON Debug, and Winsock2 Loopback (Test-First)
- **Covers:** deterministic fixed-size packet encoding, CRC32 integrity, corruption rejection, real localhost UDP send/receive.
- [ ] Write failing unit tests for round-trip encode/decode, bad magic/version/length/checksum rejection, JSON formatting, and Winsock2 loopback socket round-trip.
- [ ] Run and confirm RED failure.
- [ ] Implement `udp_protocol.*` and `signal_sender.*`.
- [ ] Build and run `jaw_tests.exe`; confirm GREEN. Commit.

### Task 5: ONNX Runtime Engine, Media Foundation Camera, and Tracking Pipeline
- **Covers:** DirectML GPU EP with automatic CPU fallback, dynamic model tensor handling, webcam enumeration & capture, threaded pipeline with tracking-by-landmarks ROI reuse.
- [ ] Implement `onnx_pose_engine.*`, `camera_mf.*`, `tracking_pipeline.*`.
- [ ] Build `jaw_engine` cleanly with zero warnings/errors.
- [ ] Run `--self-test-models` verifying both ONNX models load and infer a synthetic RGB image cleanly. Commit.

### Task 6: Win32 Native GUI, GDI Real-Time Skeleton Renderer, Icon Resource, and `jaw_monitor.exe`
- **Covers:** zero-webapp native desktop GUI, embedded `jaw.ico`, real-time confidence-colored skeleton overlay + action/speed HUD, native controls, CLI UDP monitor.
- [ ] Implement `assets/jaw.rc`, `renderer_gdi.*`, `main_win32.cpp`, `monitor_main.cpp`.
- [ ] Build full project (`jaw.exe`, `jaw_monitor.exe`, `jaw_tests.exe`), copy `onnxruntime.dll` and `DirectML.dll` alongside binaries, verify icon resource present in `jaw.exe`.
- [ ] Smoke-test `jaw.exe --self-test-models` and UDP streaming into `jaw_monitor.exe`, plus write `README.md`. Commit.

### Task 7: Final Verification and Code Review
- [ ] Run full `jaw_tests.exe` suite + self-test + check zero emojis across repo.
- [ ] Dispatch independent `code-reviewer` subagent (read-only) to review diff against design and plan; fix any Critical/Important findings with reproducing tests.
- [ ] Report final verified paths, exact commands, rulings made, and next step (Phase 2 UE 5.8 `JAWLiveLink` interpreter).
