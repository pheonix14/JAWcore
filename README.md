# JAWcore (v2.0.0)

Native Windows C++17 real-time full-body and hand/grab tracking desktop application built for Unreal Engine 5.8 (Phase 2).

No web app, no Electron, no Python runtime, and no emojis.

## What JAWcore v2.0.0 Includes
- **`jaw.exe`**: Native Win32 GUI application with embedded custom icon (`assets/jaw.ico`), live Media Foundation webcam view with confidence-colored 2D body skeleton (eyes and mouth tracking removed; nose and ears retained for head orientation), optional 21-landmark hand skeleton with pinch/fist `GRAB` ring, interactive 3D articulated mannequin viewport (drag to orbit, wheel to zoom, double-click to reset, scrolling treadmill floor proportional to detected walk/run speed), hysteresis + grace-hold tracking stabilizer, timestamped file + live UI logger (`build\logs\jaw.log` with `Open Log` and `Clear` buttons), `Mic Spk` WinMM microphone RMS speaking-level envelope (`0.0..1.0` for audio-driven mouth animation in UE 5.8), Hand Input mode selector (`Off`, `Phone Cam TCP :11237`, `Laptop Webcam`), 15-frame averaged neutral pose calibration, mirror preview toggle, and live UDP sender (`127.0.0.1:11236`).
- **`jaw_bench.exe`**: Offline/real-time Media Foundation video-file benchmark harness (`jaw_bench.exe <video> [--max-frames N] [--hands] [--out-csv file.csv]`). Measures lock %, stabilizer state counts (`SEARCH`, `ACQUIRED`, `TRACK`, `GRACE_HOLD`, `LOST`), confidence, avg/p95 DirectML latency, filtered torso/hip 2nd-difference jitter RMS, action distribution, and optional hand-detection coverage.
- **`jaw_monitor.exe`**: Console UDP signal inspector binding `127.0.0.1:<port>` (rejects invalid ports with exit code 1) that decodes and prints live `JAW1`, `JAW2`, and `JAWH` packets.
- **`jaw_tests.exe`**: Unit test suite (`15 passed, 0 failed`) covering math, One-Euro filtering, image preprocessing, BlazePose SSD anchor/landmark decoding + edge hallucination suppression, bone solver calibration + NaN safety, gait detection (including waist-up waving, invisible-leg flicker, low-presence hallucination, and shoulder-drift rejection), audio RMS envelope gate/attack/release, BlazePalm anchor generation + grab hysteresis, CRC32 `JAW1`/`JAW2`/`JAWH` round-trip/corruption tests, logger, stabilizer hysteresis, and Winsock2 loopback.

## Architecture: Thin-Client Phone Headset + Laptop GPU
All heavy ML inference runs on the laptop GPU via ONNX Runtime DirectML (`person_detection`, `pose_estimation`, `palm_detection`, `handpose_estimation`). The phone never runs ML models:
1. **Laptop webcam** -> `JAWcore` full-body tracking + locomotion (`IDLE`, `WALK`, `RUN`, `CROUCH`, `JUMP`).
2. **Laptop/headset mic** -> `MicWinMM` 16 kHz mono PCM RMS speaking envelope (`speaking_level` in `0.0..1.0`).
3. **Phone camera (thin sender)** -> streams JPEG frames over TCP port `11237` (LAN Wi-Fi or `adb reverse tcp:11237 tcp:11237`) using `JCMP` framing (`uint32 magic=0x4A434D50`, `uint32 jpeg_size` in `1..4194304`, raw JPEG bytes). `PhoneCamRx` decodes JPEG to RGB24 natively via Windows Imaging Component (WIC) and runs `OnnxHandEngine` + `GrabDetector` on the laptop GPU.
4. **Laptop -> UE 5.8 (Phase 2)** -> UDP `JAW2` (body + `speaking_level` + L/R grab summary) and `JAWH` (21 3D hand landmarks per hand) for animation and physics grabbing (such as picking up lying apples).

Full protocol and Phase 2 UE 5.8 contract: [2026-12-20-jawcore-v2-phone-and-ue5.md](docs/plans/2026-12-20-jawcore-v2-phone-and-ue5.md).

## Real Human-Video Benchmark Results (DirectML GPU)
Tested locally via `jaw_bench.exe` (test videos excluded from git and release archives) with `DirectML (GPU HighPerformance)`:

| Video (`intel-iot-devkit/sample-videos`) | Frames / Lock | Avg Conf | Pose Avg / P95 | Action Distribution (Before -> After Tuning) | Hands |
| --- | --- | --- | --- | --- | --- |
| `hand_want.mkv` (640x480 @ 30 fps, waist-up signing) | `47/47` (`100.0%`) | `0.948` | `2.84 ms` / `3.01 ms` | `IDLE=29 RUN=18` -> **`IDLE=47`** (0 false `RUN`) | `37/47` |
| `one-by-one-person-detection.mp4` (768x432 @ 10 fps) | `272/300` (`90.7%`) | `0.783` | `2.69 ms` / `4.41 ms` | `IDLE=243 WALK=2 RUN=6 CROUCH=21` -> **`IDLE=272`** | n/a |
| `face-demographics-walking.mp4` (768x432 @ 12 fps) | `159/300` (`53.0%`) | `0.872` | `2.34 ms` / `2.98 ms` | `IDLE=118 WALK=9 RUN=25 CROUCH=7` -> **`IDLE=149 WALK=2 RUN=8`** | n/a |

4-model self-test (`jaw.exe --self-test-models`) on `DirectML (GPU HighPerformance)`:
- `body_detect_ms=4.92`, `body_pose_probe_ms=2.79`
- `hand_palm_ms=3.90`, `hand_pose_probe_ms=7.49`

## Setup and Build
Requirements:
- Windows 10/11 x64
- CMake >= 3.20
- Portable `llvm-mingw` at `E:\toolchains\llvm-mingw` (installed by `scripts/setup.ps1`), OR Visual Studio 2022 (`17.14`) Build Tools with *Desktop development with C++* + Windows 11 SDK `10.0.22621.0` (run `scripts/install-vs-buildtools.ps1` elevated when ready for Phase 2 Unreal Engine 5.8 C++ plugin builds).

Fetch toolchain, ONNX Runtime DirectML 1.24.4, DirectML 1.15.4, and all 4 Apache-2.0 MediaPipe ONNX models:
```powershell
.\scripts\setup.ps1
```

Build (Release, `llvm-mingw`, static C++/unwind runtime):
```powershell
$env:PATH = "E:\toolchains\llvm-mingw\bin;$env:PATH"
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=E:/toolchains/llvm-mingw/bin/clang++.exe `
  -DCMAKE_RC_COMPILER=E:/toolchains/llvm-mingw/bin/llvm-windres.exe
cmake --build build
```

Test, self-test, and benchmark:
```powershell
.\build\jaw_tests.exe
.\build\jaw.exe --self-test-models
.\build\jaw_bench.exe path\to\video.mp4 --hands --max-frames 300
```

## Running
1. Double-click `jaw.exe` (works on clean Windows without `llvm-mingw` on `PATH`).
2. Select your webcam (default: `ACER HD User Facing`), choose Hand Input (`Off`, `Phone Cam TCP :11237`, or `Laptop Webcam`), optionally enable `Mic Spk`, and click **START TRACKING**.
3. Stand facing the camera in frame and click **CALIBRATE NEUTRAL POSE**.
4. Inspect outgoing UDP packets in another terminal:
   ```powershell
   .\jaw_monitor.exe 11236
   ```

## UDP Packet Interfaces (`< 1200` bytes, IEEE CRC32, `127.0.0.1:11236`)
All packets are little-endian packed structs with Unreal Engine left-handed Z-up metric coordinates (`X`=forward toward camera, `Y`=character right, `Z`=up). `bone_quats[15][4]` are **component-space segment orientations** `(w, x, y, z)`, not parent-relative locals.

- **`JawPosePacketV1` (`magic = 0x4A415731` / `"JAW1"`, `version = 1`)**: Backward-compatible body pose + gait metrics + 15 bone quats + 33 world landmarks.
- **`JawPosePacketV2` (`magic = 0x4A415732` / `"JAW2"`, `version = 2`)**: Body pose + gait metrics + `speaking_level` (`0.0..1.0` mic RMS) + L/R `hand_valid`, `hand_grabbing`, `hand_grab_strength`, `hand_pinch_ratio`, `hand_wrist_ue[2][3]` + 15 bone quats + 33 world landmarks.
- **`JawHandPacketV1` (`magic = 0x4A415748` / `"JAWH"`, `version = 1`)**: Per-hand (`hand_index`: `0`=left, `1`=right) `is_grabbing`, `grab_strength`, `pinch_ratio`, and 21 metric 3D hand landmarks (`landmarks_ue[21][3]`).

Exact struct definitions: [udp_protocol.hpp](src/core/udp_protocol.hpp).
