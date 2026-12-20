# JAW Body Tracker (Phase 1)

Native Windows C++17 real-time full-body tracking desktop application that reads your webcam, draws a live confidence-colored skeleton overlay with smart gait/running detection on screen, and streams compact binary UDP tracking packets (`JawPosePacketV1`) ready for Unreal Engine 5.8 (Phase 2).

No web app, no Electron, no Python runtime, and no emojis.

## What Phase 1 Includes
- `jaw.exe`: Native Win32 GUI application with embedded custom icon (`assets/jaw.ico`), live Media Foundation webcam view with confidence-colored 2D skeleton overlay, interactive 3D articulated mannequin viewport (drag to orbit, wheel to zoom, double-click to reset, scrolling treadmill floor proportional to detected walk/run speed), hysteresis + grace-hold tracking stabilizer to eliminate on/off detection flicker, timestamped file + live UI logger (`build\logs\jaw.log` with `Open Log` and `Clear` buttons), action badge (`IDLE`, `WALK`, `RUN`, `CROUCH`, `JUMP`), 15-frame averaged neutral pose calibration, mirror preview toggle, and live UDP sender (`127.0.0.1:11236`).
- `jaw_monitor.exe`: Console UDP signal inspector that binds to `127.0.0.1:<port>` and decodes/prints live `JawPosePacketV1` packets.
- `jaw_tests.exe`: Unit test suite covering math, One-Euro filtering, image preprocessing, BlazePose SSD anchor/landmark decoding, bone solver calibration + NaN safety, gait detection, CRC32 UDP protocol validation, and Winsock2 loopback round-trip.

## Setup and Build
Requirements:
- Windows 10/11 x64
- CMake >= 3.20
- Portable `llvm-mingw` at `E:\toolchains\llvm-mingw` (installed by `scripts/setup.ps1`), OR Visual Studio 2022 (`17.14`) Build Tools with *Desktop development with C++* + Windows 11 SDK `10.0.22621.0` (run `scripts/install-vs-buildtools.ps1` elevated when ready for Phase 2 Unreal Engine 5.8 plugin builds).

Fetch toolchain, ONNX Runtime DirectML 1.24.4, DirectML 1.15.4, and Apache-2.0 MediaPipe ONNX models:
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
ctest --test-dir build --output-on-failure
.\build\jaw.exe --self-test-models
```

## Running
1. Double-click `build\jaw.exe` (or run `.\build\jaw.exe`).
2. Select your camera (default: `ACER HD User Facing`) and click **START TRACKING**.
3. Stand facing the camera in frame and click **CALIBRATE NEUTRAL POSE** so neutral joint rotations normalize cleanly.
4. Walk, jog/run in place, crouch, or jump to watch the skeleton overlay, action badge, speed meter, and UDP packet counter update live.
5. Inspect outgoing signals in another terminal:
   ```powershell
   .\build\jaw_monitor.exe 11236
   ```

## Phase 2 Interface: `JawPosePacketV1` (UDP)
Little-endian, packed struct (size < 1200 bytes, IEEE CRC32 protected, default `127.0.0.1:11236`):
- `magic`: `0x4A415731` (`"JAW1"`)
- `version`: `1`
- `flags`: bit 0 = tracking valid, bit 1 = calibrated
- `seq`: monotonic packet counter
- `timestamp_us`: steady clock microseconds
- `confidence`: pose presence score `[0.0, 1.0]`
- `action`: `0=IDLE, 1=WALK, 2=RUN, 3=CROUCH, 4=JUMP`
- `speed`: normalized locomotion speed `[0.0, 1.0]`
- `cadence_hz`, `torso_lean_deg`, `facing_yaw_deg`
- `bone_quats[15][4]`: **component-space segment orientations** `(w, x, y, z)` in Unreal Engine left-handed Z-up convention (`X`=forward toward camera, `Y`=character right, `Z`=up) for `pelvis`, `spine_02`, `head`, `upperarm_l/r`, `lowerarm_l/r`, `hand_l/r`, `thigh_l/r`, `calf_l/r`, `foot_l/r` (not parent-relative locals)
- `world_ue[33][3]`: 33 metric world landmarks in Unreal Engine left-handed Z-up convention
- `crc32`: IEEE CRC32 over preceding bytes

Exact struct definition: [udp_protocol.hpp](src/core/udp_protocol.hpp).
