# JAWcore v2 Roadmap and Architecture

Date: 2026-12-20. Status: draft captured after Phase 1 (`JAWcore v1.0.0`) base release.

## Summary of User Direction for v2
1. **No face, eye, or mouth landmark tracking.** Keep only head orientation (nose/ears for head yaw/pitch/roll and forward visor direction). Mouth animation in Unreal Engine will be driven by **speaking audio amplitude (mic RMS)** instead of camera face mesh tracking.
2. **Real human-video test bench (`jaw_bench.exe`).** Test `JAWcore` offline and in real time against permissive/CC0 human movement videos (standing, walking, running in place, crouching, jumping) so tracking stability, action classification, jitter, and latency can be measured objectively and tuned for `JAWcore v2`.
3. **Full hardware workflow (thin-client phone headset + laptop GPU compute):**
   - **Laptop (`JAWcore` host):** Tracks full body and locomotion from the laptop webcam, receives the phone camera stream, runs **hand and finger tracking** on the laptop GPU (DirectML), runs **pinch/grab detection**, computes simple mic RMS speaking level, renders/runs Unreal Engine 5.8, and streams live headset display frames back to the phone.
   - **Phone (headset + camera sensor only):** Does **not** run heavy ML inference. Acts strictly as a lightweight:
     1. Display receiver showing the real-time Unreal Engine world view (where the user is right now, optionally stereo SBS + basic IMU head rotation).
     2. Camera streamer sending compressed low-latency JPEG/H.264 frames of the user's hands over USB/LAN Wi-Fi to the laptop.

## Why Keep Heavy ML Off the Phone
Running BlazePose + Palm Detection + 21-point Hand Pose + Unreal rendering on a phone drains battery, overheats quickly, and adds latency. Keeping the phone as a thin camera-sender + video-receiver lets the laptop's DirectML GPU handle:
- `person_detection_mediapipe` + `pose_estimation_mediapipe` (~5 ms/frame each verified on Phase 1 DirectML)
- `palm_detection_mediapipe` + `handpose_estimation_mediapipe` (already available in `opencv/opencv_zoo`, Apache-2.0)
- Pinch/grab solver (`thumb_tip` to `index_tip` / `middle_tip` distance + hysteresis)

## Target v2 Pipeline Diagram

```mermaid
flowchart LR
    CamLaptop["Laptop Webcam"] --> JawBody["JAWcore Body Tracker (DirectML)"]
    Mic["Headset / Laptop Mic"] --> AudioRMS["RMS Speaking Envelope"]
    PhoneCam["Phone Camera (Thin Sender)"] -->|"USB / LAN JPEG or H.264"| JawHands["JAWcore Hand + Finger + Grab Solver (DirectML)"]
    PhoneIMU["Phone IMU (Optional)"] --> UE5["Unreal Engine 5.8 (JAWLiveLink)"]
    JawBody -->|"JawPosePacketV2 (UDP)"| UE5
    JawHands -->|"Hand Joints + Grab State (UDP)"| UE5
    AudioRMS -->|"Speaking Level 0..1"| UE5
    UE5 -->|"Physics Grab: Lying Apples"| World["UE5 Scene"]
    UE5 -->|"Low-Latency Video Stream"| PhoneView["Phone Headset Display"]
```

## Planned v2 Modules and Changes
1. **Remove face/eye/mouth tracking edges from 2D overlay and packet focus.**
   - Drop eye/mouth lines in `kSkeletonEdges` (`src/core/pose_types.hpp`).
   - Keep `LM_NOSE`, `LM_LEFT_EAR`, `LM_RIGHT_EAR` solely for head orientation (`BONE_HEAD`).
   - Add `float speaking_level` (`0.0..1.0` from WASAPI microphone RMS envelope) to `JawPosePacketV2`.
2. **Video-file benchmark harness (`jaw_bench.exe`).**
   - Extend Media Foundation reader (`IMFSourceReaderFromURL`) to read local `.mp4` test videos frame-by-frame.
   - Report lock %, `GRACE_HOLD` count, `LOST` events, avg/p95 inference ms, action timeline (`IDLE`/`WALK`/`RUN`/`CROUCH`/`JUMP`), and landmark jitter RMS.
   - Download/test permissive CC0 human walking/running/crouching clips locally (never commit copyrighted video files into git).
3. **Phone thin-client hand/finger + grab pipeline (`JawHandPacketV1` / `JawPosePacketV2`).**
   - Laptop UDP/TCP receiver accepts phone camera frames (starting with simple MJPEG over LAN/ADB USB port forward for lowest setup friction).
   - Run `opencv/opencv_zoo` `palm_detection_mediapipe` + `handpose_estimation_mediapipe` (Apache-2.0) on the phone camera feed via ONNX Runtime DirectML on the laptop GPU.
   - Export 21 hand landmarks per hand plus binary `is_grabbing` + `grab_strength` (`0..1`) with hysteresis so Unreal Engine 5.8 can cleanly pick up, hold, and drop physics props (such as apples lying on a table/ground).
4. **Unreal Engine 5.8 Phase 2 (`JAWLiveLink` Plugin + Grab Interaction Demo).**
   - Custom `ILiveLinkSource` reading `JAW1`/`JAW2` UDP packets onto the Third Person Mannequin (`Manny`/`Quinn`, ready to retarget to custom character later).
   - Locomotion bridge mapping `speed` + `action` (`WALK`/`RUN`) to character movement.
   - Hand grab component attaching/detaching nearby grabbable physics actors (apples) using `is_grabbing` + hand socket transform.
   - Audio-driven mouth blendshape/jaw bone hook fed by `speaking_level`.
