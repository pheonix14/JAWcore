# Third-Party Notices

JAWcore bundles or downloads the following third-party software and model assets:

1. **ONNX Runtime (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`)**
   - Source: Microsoft NuGet package `Microsoft.ML.OnnxRuntime.DirectML` v1.24.4
   - License: MIT License (Copyright Microsoft Corporation)
   - URL: https://github.com/microsoft/onnxruntime

2. **DirectML (`DirectML.dll`)**
   - Source: Microsoft NuGet package `Microsoft.AI.DirectML` v1.15.4
   - License: Microsoft Software License Terms (redistributable Windows DirectML runtime; see `scripts/setup.ps1` to re-fetch from NuGet)
   - URL: https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4

3. **RTMO-s Single-Stage Pose ONNX Model (`rtmo-s.onnx`)**
   - Source: OpenMMLab MMPose (`bukuroo/RTMO-ONNX` ONNX export)
   - License: Apache License 2.0
   - URLs:
     - https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo
     - https://huggingface.co/bukuroo/RTMO-ONNX

4. **MediaPipe BlazePose ONNX Models (`person_detection_mediapipe_2023mar.onnx`, `pose_estimation_mediapipe_2023mar.onnx`, fallback)**
   - Source: `opencv/opencv_zoo`
   - License: Apache License 2.0
   - URL: https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe

4. **MediaPipe Palm & HandPose ONNX Models (`palm_detection_mediapipe_2023feb.onnx`, `handpose_estimation_mediapipe_2023feb.onnx`)**
   - Source: `opencv/opencv_zoo`
   - License: Apache License 2.0
   - URLs:
     - https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe
     - https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe

5. **Benchmark Test Videos (local test-only, not bundled in release zip)**
   - Source: `intel-iot-devkit/sample-videos` (`one-by-one-person-detection.mp4`, `face-demographics-walking.mp4`, `hand_want.mkv`)
   - URL: https://github.com/intel-iot-devkit/sample-videos

6. **Build Toolchain (not bundled in release zip)**
   - `llvm-mingw` 20261215 (`E:\toolchains\llvm-mingw`), fetched separately by `scripts/setup.ps1`
   - URL: https://github.com/mstorsjo/llvm-mingw
