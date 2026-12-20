# JAWcore v2: Thin-Client Phone Protocol and Phase 2 UE 5.8 Contract

Date: 2026-12-20. Status: wire protocols implemented in `JAWcore v2.0.0`; Unreal Engine 5.8 C++ plugin implementation belongs to Phase 2 (requires Visual Studio 2022 Build Tools installed elevated via `scripts/install-vs-buildtools.ps1`).

## 1. Thin-Client Phone Camera Protocol (`PhoneCamRx`)
Heavy ML inference stays on the laptop GPU. The phone captures camera frames, compresses each frame to JPEG, and streams it over TCP to the laptop (`PhoneCamRx`, default port `11237`).

- **Transport:** TCP client (phone) -> TCP server (laptop `0.0.0.0:11237`).
  - Over USB (lowest latency, no Wi-Fi jitter): run `adb reverse tcp:11237 tcp:11237` and connect the phone sender to `127.0.0.1:11237`.
  - Over LAN Wi-Fi: connect the phone sender to `<laptop_lan_ip>:11237` (allow inbound TCP `11237` on Windows Firewall private profile).
- **Frame header (8 bytes, little-endian):**
  - `magic` (`uint32_t`): `0x4A434D50` (`"JCMP"`, ASCII bytes `0x50 0x4D 0x43 0x4A` on wire).
  - `jpeg_size` (`uint32_t`): byte length of the following JPEG payload, strictly `1 .. 4194304` (4 MB max).
- **Frame body:** raw JPEG bytes (`jpeg_size` bytes), maximum decoded dimensions `4096 x 4096`.
- **Laptop decode:** native Windows Imaging Component (WIC) `GUID_WICPixelFormat24bppRGB`, passed directly into `OnnxHandEngine` (`palm_detection_mediapipe_2023feb.onnx` + `handpose_estimation_mediapipe_2023feb.onnx`, DirectML GPU) and `GrabDetector`.
- **Recommended phone stream settings:** `640x480` or `480x360` at `30 fps`, JPEG quality `70-80` (~20-45 KB/frame -> ~5-11 Mbps LAN/USB, negligible phone CPU/battery load).
- **Reference implementation:** [phone_cam_rx.hpp](../../src/engine/phone_cam_rx.hpp), [phone_cam_rx.cpp](../../src/engine/phone_cam_rx.cpp).

## 2. UE 5.8 `JAWLiveLink` Receiver Contract (UDP `:11236`)
All UDP structs are packed little-endian, `< 1200` bytes (under standard MTU), protected by IEEE CRC32 over all preceding bytes, and use Unreal Engine left-handed Z-up meters (`X` = forward toward camera, `Y` = character right, `Z` = up).

Exact definitions: [udp_protocol.hpp](../../src/core/udp_protocol.hpp).

### `JawPosePacketV2` (`magic = 0x4A415732` / `"JAW2"`, `version = 2`)
- **Validation:** check `len == sizeof(JawPosePacketV2)`, `magic == 0x4A415732`, `version == 2`, `action <= 4`, and matching IEEE CRC32. Fall back to `JawPosePacketV1` (`0x4A415731`) if receiving from a v1 sender.
- **Body Animation (`Manny` / `Quinn` Third Person template, retargetable later):**
  - `bone_quats[15][4]` (`w, x, y, z`) are **component-space segment orientations** for `pelvis`, `spine_02`, `head`, `upperarm_l/r`, `lowerarm_l/r`, `hand_l/r`, `thigh_l/r`, `calf_l/r`, `foot_l/r`. Convert to parent-relative locals against the target skeleton's ref-pose hierarchy rather than applying directly as additive locals.
  - `head` uses nose/ears orientation only (no camera eye/mouth tracking).
- **Locomotion:**
  - `action`: `0=IDLE, 1=WALK, 2=RUN, 3=CROUCH, 4=JUMP`.
  - `speed`: `[0.0, 1.0]` normalized locomotion speed (map to `MaxWalkSpeed` / AnimBP BlendSpace 1D).
  - `cadence_hz`, `torso_lean_deg`, `facing_yaw_deg` drive lean and stride playback rate.
- **Audio-Driven Mouth Animation:**
  - `speaking_level`: `[0.0, 1.0]` mic RMS envelope from `MicWinMM`. Map directly to a morph target (`jawOpen` / `MouthOpen`) or jaw bone pitch inside the character AnimBP (`speaking_level * MaxJawOpenDeg`).
- **Hand Grab Summary (quick path without parsing full 21 landmarks):**
  - `hand_valid[2]`, `hand_grabbing[2]`, `hand_grab_strength[2]` (`0..1`), `hand_pinch_ratio[2]`, `hand_wrist_ue[2][3]` (`[0]=left`, `[1]=right`).

### `JawHandPacketV1` (`magic = 0x4A415748` / `"JAWH"`, `version = 1`)
- Sent per valid detected hand (`hand_index`: `0=left`, `1=right`).
- `is_grabbing` (`0/1` with hysteresis from thumb-index pinch + fist curl), `grab_strength` (`0..1`), `pinch_ratio`.
- `landmarks_ue[21][3]`: 21 metric 3D hand landmarks in UE left-handed Z-up convention for full finger articulation.

## 3. UE 5.8 Apple-Grab Interaction Contract
Target scenario: user walks/runs in place via laptop webcam, looks around via phone headset display, and reaches out with hands seen by the phone camera to pick up lying apples in the scene.

1. **Grabbable Actor (`UJAWGrabbableComponent` or tag `"JAWGrabbable"`):**
   - Static mesh (e.g., apple) with `Simulate Physics = true`, `Collision Preset = PhysicsActor`, small mass (`0.15-0.25 kg`).
2. **Hand Grabber Component (`UJAWHandGrabComponent` on `hand_l` / `hand_r` sockets):**
   - Maintains a small sphere overlap probe (`radius ~ 10-14 cm`) at the `hand_l` / `hand_r` socket (driven by `hand_wrist_ue` or full body wrist bone + `JAWH` hand pose).
   - **Acquire:** on rising edge `is_grabbing == 1` (or `grab_strength >= 0.72` while empty), find nearest `"JAWGrabbable"` actor within probe radius, disable physics simulation on it, and `AttachToComponent` to the hand socket (`KeepWorld` or palm offset).
   - **Release:** on falling edge `is_grabbing == 0` (hysteresis already applied in `JAWcore` `GrabDetector`), detach (`KeepWorld`), re-enable physics simulation, and apply recent smoothed hand velocity as linear throw/drop impulse.
3. **Headset Display Return Stream (Phone Receiver, next step after `JAWLiveLink`):**
   - Stream rendered UE 5.8 viewport frames (optional stereo SBS) over USB/LAN back to the thin-client phone viewer (low-latency H.264/MJPEG). No ML runs on the phone.

## 4. Phase 2 Prerequisite
Unreal Engine 5.8 (`E:\UE_5.8`) C++ plugin compilation requires Visual Studio 2022 (`17.14`) Build Tools with *Desktop development with C++* and Windows 11 SDK `10.0.22621.0`. Run `scripts/install-vs-buildtools.ps1` from an elevated PowerShell prompt when ready to build `JAWLiveLink`.
