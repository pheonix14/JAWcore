# Third-Party Notices

JAWcore bundles or downloads the following third-party software and model assets:

1. **ONNX Runtime (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`)**
   - Source: Microsoft NuGet package `Microsoft.ML.OnnxRuntime.DirectML` v1.24.4
   - License: MIT License (Copyright Microsoft Corporation)
   - URL: https://github.com/microsoft/onnxruntime

2. **DirectML (`DirectML.dll`)**
   - Source: Microsoft NuGet package `Microsoft.AI.DirectML` v1.15.4
   - License: Microsoft Software License Terms (redistributable Windows DirectML runtime; see `licenses/DirectML-LICENSE.txt` in release zip or `scripts/setup.ps1` to re-fetch from NuGet)
   - URL: https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4

3. **MediaPipe BlazePose ONNX Models (`models/person_detection_mediapipe_2023mar.onnx`, `models/pose_estimation_mediapipe_2023mar.onnx`)**
   - Source: `opencv/opencv_zoo`
   - License: Apache License 2.0
   - URL: https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe

4. **MediaPipe Palm & Hand Pose ONNX Models (`models/palm_detection_mediapipe_2023feb.onnx`, `models/handpose_estimation_mediapipe_2023feb.onnx`)**
   - Source: `opencv/opencv_zoo`
   - License: Apache License 2.0
   - URL: https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe
   - URL: https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe

5. **Benchmark Test Videos (local testing only, NOT bundled in git or release archives)**
   - Source: `intel-iot-devkit/sample-videos` (`one-by-one-person-detection.mp4`, `face-demographics-walking.mp4`, `hand_want.mkv`)
   - URL: https://github.com/intel-iot-devkit/sample-videos

6. **Build Toolchain (not bundled in release zip)**
   - `llvm-mingw` 20261215 (`E:\toolchains\llvm-mingw`), fetched separately by `scripts/setup.ps1`
   - URL: https://github.com/mstorsjo/llvm-mingw
