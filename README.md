# JAWcore v2

Native Windows C++17 real-time full-body, hand/grab, and speaking-level tracking desktop application that reads your webcam (plus optional thin-client phone camera), draws a live confidence-colored skeleton + hand/grab overlay with an interactive 3D mannequin, and streams compact binary UDP tracking packets (`JawPosePacketV2` + `JawHandPacketV1`, backward-compatible with `JawPosePacketV1`) ready for Unreal Engine 5.8 (Phase 2).

No web app, no Electron, no Python runtime.

BUILT SPECIALLY FOR JAWO AND JAWO2. UPDATES SOON!!!!


## What v2 Includes
- `jaw.exe`: Native Win32 GUI application with embedded custom icon (`assets/jaw.ico`), single-stage **`RTMO-s`** (`Apache-2.0`, DirectML GPU) body tracking with automatic BlazePose fallback, `Depth F/B` toggle (`[-0.80, +0.80] m`), front/back body-turning yaw detection, extra-stable head smoothing, forward-arm Z prior so crossed hands stay in front of the torso, **pinch-only** 21-point hand grab detection (`thumb_tip` to `index_tip` hysteresis), custom cel-shaded manhwa **3D human Z-buffered rig** (drag to orbit, wheel to zoom, double-click to reset), timestamped file + live UI logger (`build\logs\jaw.log`), `Mic` WinMM RMS speaking-level meter, `Hand/Grab Input` selector (`Off`, `Phone Cam (TCP :11237)` with bidirectional `JAWP` pinch/depth/yaw feedback, `Laptop Webcam`), and live UDP sender (`127.0.0.1:11236`).
- `jaw_bench.exe`: Real-video benchmark harness (`--rtmo`, `--hands`) using Windows Media Foundation to measure lock %, `GRACE_HOLD`/`LOST` counts, avg/p95 DirectML latency, and jitter RMS.
- `jaw_monitor.exe`: Console UDP signal inspector that binds to `127.0.0.1:<port>` and decodes/prints live `JAW1`, `JAW2`, and `JAWH` packets.
- `jaw_tests.exe`: Unit test suite (`15/15` passing).
- **Thin-Client Phone App (`JAWcoreCam.apk`, attached to release):** Native C++17 `libjawcam.so` (`arm64-v8a`) + minimal landscape Camera2 shell streaming `JCMP` JPEG frames over TCP `:11237` (zero ML on phone) with fullscreen South Iceland world view, falling red apples, and real-time `JAWP` pinch/depth/yaw feedback.

## Real-Video Benchmark Results (DirectML GPU)
| Video | Frames | Lock % | Pose Avg / P95 | Actions | Hands |
|---|---|---|---|---|---|
| `hand_want.mkv` (640x480 @ 30fps, `--hands`) | 47 | 100.0% | 2.96 ms / 3.16 ms | `IDLE=47` (0 false `RUN`) | 37/47 |
| `one-by-one-person-detection.mp4` (768x432 @ 10fps) | 300 | 90.7% | 2.63 ms / 4.51 ms | `IDLE=253 RUN=8 JUMP=11` | - |
| `face-demographics-walking.mp4` (768x432 @ 12fps) | 300 | 53.0% | 2.40 ms / 3.29 ms | `IDLE=133 RUN=8 JUMP=18` | - |

## Setup and Build
Requirements:
- Windows 10/11 x64
- CMake >= 3.20
- Portable `llvm-mingw` at `E:\toolchains\llvm-mingw` (installed by `scripts/setup.ps1`), OR Visual Studio 2022 (`17.14`) Build Tools with *Desktop development with C++* + Windows 11 SDK `10.0.22621.0` (run `scripts/install-vs-buildtools.ps1` elevated when ready for Phase 2 Unreal Engine 5.8 plugin builds).

Fetch toolchain, ONNX Runtime DirectML 1.24.4, DirectML 1.15.4, and all 4 Apache-2.0 MediaPipe ONNX models:
```powershell
.\scripts\setup.ps1
```

Build (Release, `llvm-mingw`):
```powershell
$env:PATH = "E:\toolchains\llvm-mingw\bin;$env:PATH"
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=E:/toolchains/llvm-mingw/bin/clang++.exe `
  -DCMAKE_RC_COMPILER=E:/toolchains/llvm-mingw/bin/llvm-windres.exe
cmake --build build
```

Test and verify:
```powershell
.\build\jaw_tests.exe
.\build\jaw.exe --self-test-models
```

## Running
1. Double-click `build\jaw.exe` (or run `.\build\jaw.exe`).
2. Select your camera (default: `ACER HD User Facing`) and click **START TRACKING**.
3. Stand facing the camera in frame (full body or waist-up with clear shoulders/hips) and click **CALIBRATE NEUTRAL POSE**.
4. Choose `Hand/Grab Input`: `Phone Cam (TCP :11237)` for the thin-client phone headset workflow, or `Laptop Webcam` to test hand pinch/grab on the laptop camera.
5. Inspect outgoing signals in another terminal:
   ```powershell
   .\build\jaw_monitor.exe 11236
   ```

## Phase 2 Interface: `JawPosePacketV2` (`JAW2`) & `JawHandPacketV1` (`JAWH`)
Little-endian packed structs, IEEE CRC32 protected, default `127.0.0.1:11236`:
- `JawPosePacketV2` (`0x4A415732` `"JAW2"`): extends `JAW1` with `speaking_level` (`0..1` mic RMS) and 2-hand grab summary (`hand_valid[2]`, `hand_grabbing[2]`, `hand_grab_strength[2]`, `hand_wrist_ue[2][3]`).
- `JawHandPacketV1` (`0x4A415748` `"JAWH"`): 21 3D hand landmarks in UE coordinates, `is_grabbing`, `grab_strength`, and `pinch_ratio`.
- Exact struct definitions: [udp_protocol.hpp](src/core/udp_protocol.hpp).
- Thin-client phone + UE 5.8 Phase 2 contract: [2026-12-20-jawcore-v2-phone-and-ue5.md](docs/plans/2026-12-20-jawcore-v2-phone-and-ue5.md).
