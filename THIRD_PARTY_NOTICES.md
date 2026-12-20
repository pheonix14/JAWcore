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

3. **MediaPipe BlazePose ONNX Models (`models/*.onnx`)**
   - Source: `opencv/opencv_zoo` (`person_detection_mediapipe_2023mar.onnx`, `pose_estimation_mediapipe_2023mar.onnx`)
   - License: Apache License 2.0
   - URL: https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe

4. **Build Toolchain (not bundled in release zip)**
   - `llvm-mingw` 20261215 (`E:\toolchains\llvm-mingw`), fetched separately by `scripts/setup.ps1`
   - URL: https://github.com/mstorsjo/llvm-mingw
