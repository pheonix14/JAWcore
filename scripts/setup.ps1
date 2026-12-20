param(
    [switch]$SkipToolchain
)
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$ThirdParty = Join-Path $Root 'third_party'
$OrtDir = Join-Path $ThirdParty 'onnxruntime'
$ModelsDir = Join-Path $Root 'models'
$ToolchainRoot = 'E:\toolchains'
$LlvmMingwDir = Join-Path $ToolchainRoot 'llvm-mingw'

New-Item -ItemType Directory -Force -Path $ThirdParty, $OrtDir, $ModelsDir | Out-Null

function Fetch-File {
    param([string]$Url, [string]$OutFile)
    if ((Test-Path $OutFile) -and ((Get-Item $OutFile).Length -gt 0)) {
        Write-Host "Already present: $OutFile"
        return
    }
    Write-Host "Downloading: $Url"
    & curl.exe -fSL --retry 3 --retry-delay 2 -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download $Url"
    }
}

# 1. Portable llvm-mingw (UCRT x86_64) on E: to keep C: free
if (-not $SkipToolchain) {
    $ClangExe = Join-Path $LlvmMingwDir 'bin\clang++.exe'
    if (-not (Test-Path $ClangExe)) {
        New-Item -ItemType Directory -Force -Path $ToolchainRoot | Out-Null
        $MingwZip = Join-Path $ToolchainRoot 'llvm-mingw-20261215-ucrt-x86_64.zip'
        $MingwUrl = 'https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/llvm-mingw-20261215-ucrt-x86_64.zip'
        Fetch-File -Url $MingwUrl -OutFile $MingwZip
        Write-Host "Extracting llvm-mingw to $ToolchainRoot ..."
        Expand-Archive -Path $MingwZip -DestinationPath $ToolchainRoot -Force
        $Extracted = Get-ChildItem -Path $ToolchainRoot -Directory -Filter 'llvm-mingw-*' | Select-Object -First 1
        if ($null -eq $Extracted) { throw "Extracted llvm-mingw folder not found" }
        if (Test-Path $LlvmMingwDir) { Remove-Item -Recurse -Force $LlvmMingwDir }
        Rename-Item -Path $Extracted.FullName -NewName 'llvm-mingw'
        Remove-Item -Force $MingwZip
    } else {
        Write-Host "Already present: $ClangExe"
    }
}

# 2. ONNX Runtime DirectML 1.24.4 + Microsoft.AI.DirectML 1.15.4 (NuGet native packages)
$OrtInclude = Join-Path $OrtDir 'include'
$OrtLib = Join-Path $OrtDir 'lib'
$OrtBin = Join-Path $OrtDir 'bin'
New-Item -ItemType Directory -Force -Path $OrtInclude, $OrtLib, $OrtBin | Out-Null

if (-not (Test-Path (Join-Path $OrtBin 'onnxruntime.dll'))) {
    $OrtNupkg = Join-Path $ThirdParty 'ort_directml_1.24.4.zip'
    Fetch-File -Url 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg' -OutFile $OrtNupkg
    $OrtTmp = Join-Path $ThirdParty 'ort_tmp'
    if (Test-Path $OrtTmp) { Remove-Item -Recurse -Force $OrtTmp }
    Expand-Archive -Path $OrtNupkg -DestinationPath $OrtTmp -Force
    Copy-Item -Recurse -Force (Join-Path $OrtTmp 'build\native\include\*') $OrtInclude
    Copy-Item -Force (Join-Path $OrtTmp 'runtimes\win-x64\native\onnxruntime.dll') $OrtBin
    Copy-Item -Force (Join-Path $OrtTmp 'runtimes\win-x64\native\onnxruntime.lib') $OrtLib
    if (Test-Path (Join-Path $OrtTmp 'runtimes\win-x64\native\onnxruntime_providers_shared.dll')) {
        Copy-Item -Force (Join-Path $OrtTmp 'runtimes\win-x64\native\onnxruntime_providers_shared.dll') $OrtBin
    }
    Remove-Item -Recurse -Force $OrtTmp
    Remove-Item -Force $OrtNupkg
} else {
    Write-Host "Already present: onnxruntime.dll"
}

if (-not (Test-Path (Join-Path $OrtBin 'DirectML.dll'))) {
    $DmlNupkg = Join-Path $ThirdParty 'dml_1.15.4.zip'
    Fetch-File -Url 'https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg' -OutFile $DmlNupkg
    $DmlTmp = Join-Path $ThirdParty 'dml_tmp'
    if (Test-Path $DmlTmp) { Remove-Item -Recurse -Force $DmlTmp }
    Expand-Archive -Path $DmlNupkg -DestinationPath $DmlTmp -Force
    Copy-Item -Force (Join-Path $DmlTmp 'bin\x64-win\DirectML.dll') $OrtBin
    Remove-Item -Recurse -Force $DmlTmp
    Remove-Item -Force $DmlNupkg
} else {
    Write-Host "Already present: DirectML.dll"
}

# 3. RTMO-s single-stage pose model (Apache-2.0, primary body tracker)
Fetch-File `
    -Url 'https://huggingface.co/bukuroo/RTMO-ONNX/resolve/main/rtmo-s.onnx' `
    -OutFile (Join-Path $ModelsDir 'rtmo-s.onnx')

# 4. MediaPipe BlazePose / Palm / HandPose ONNX models from opencv/opencv_zoo (Apache-2.0)
Fetch-File `
    -Url 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx' `
    -OutFile (Join-Path $ModelsDir 'person_detection_mediapipe_2023mar.onnx')

Fetch-File `
    -Url 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/pose_estimation_mediapipe/pose_estimation_mediapipe_2023mar.onnx' `
    -OutFile (Join-Path $ModelsDir 'pose_estimation_mediapipe_2023mar.onnx')

Fetch-File `
    -Url 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx' `
    -OutFile (Join-Path $ModelsDir 'palm_detection_mediapipe_2023feb.onnx')

Fetch-File `
    -Url 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx' `
    -OutFile (Join-Path $ModelsDir 'handpose_estimation_mediapipe_2023feb.onnx')

Write-Host "Setup complete."
