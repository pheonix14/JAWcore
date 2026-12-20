# JAWcore v2 Thin-Client Phone & UE 5.8 Phase 2 Contract

## 1. Thin-Client Phone Camera Protocol (`TCP :11237`)
The phone performs **zero ML inference**. It streams compressed JPEG frames from the phone camera to the laptop's `PhoneCamRx` (`src/engine/phone_cam_rx.cpp`) over USB (ADB `adb forward tcp:11237 tcp:11237`) or LAN Wi-Fi:

- **Frame Header (8 bytes, little-endian):**
  - `magic[4]`: ASCII `"JCMP"` (`0x504D434A`)
  - `payload_bytes`: `uint32_t` JPEG byte length (`1 .. 4,194,304` bytes)
- **Payload:** Standard baseline JPEG image bytes (`payload_bytes` long), decoded on the laptop via Windows Imaging Component (WIC) to RGB24 and fed into `OnnxHandEngine` (DirectML GPU).

## 2. Unreal Engine 5.8 `JAWLiveLink` Receiver Contract (`UDP :11236`)
- **Body + Locomotion + Speaking + Grab Summary (`JawPosePacketV2`, magic `JAW2`):**
  - Drive `Manny`/`Quinn` (or custom retargeted character) component-space bone orientations from `bone_quats[15][4]`.
  - Drive `CharacterMovementComponent` speed/state from `action` (`IDLE`, `WALK`, `RUN`, `CROUCH`, `JUMP`) and normalized `speed` (`0..1`).
  - Drive mouth/jaw morph target or `jaw` bone rotation from `speaking_level` (`0..1`, derived from WinMM mic RMS).
- **21-Point Hand + Apple-Grab (`JawHandPacketV1`, magic `JAWH`):**
  - Each detected hand (`hand_index` `0` or `1`) emits 21 UE-space landmarks (`landmarks_ue[21][3]`), `is_grabbing` (`0` or `1` with pinch/fist hysteresis), and `grab_strength` (`0..1`).
  - **Apple-Grab Component:** Attach a sphere overlap around the UE hand socket (`hand_l` / `hand_r` or `hand_wrist_ue`). When `is_grabbing` transitions `0 -> 1`, disable physics on the nearest overlapping `AJawGrabbableActor` (e.g. lying apple) and attach it to the hand socket; when `is_grabbing` transitions `1 -> 0`, detach and re-enable physics.

## 3. Phase 2 Build Prerequisite
Compiling the UE 5.8 C++ `JAWLiveLink` plugin requires Visual Studio 2022 (`17.14`) Build Tools with *Desktop development with C++* and Windows 11 SDK `10.0.22621.0` (run `scripts/install-vs-buildtools.ps1` from an elevated PowerShell prompt).
