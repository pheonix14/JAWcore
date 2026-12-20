# Optional helper for Phase 2 (Unreal Engine 5.8 C++ plugin compilation).
# Run this script from an elevated (Administrator) PowerShell terminal.
# Installs Visual Studio 2022 Build Tools onto E:\VS2022BuildTools to preserve C: space.

$ErrorActionPreference = 'Stop'
$InstallPath = 'E:\VS2022BuildTools'

Write-Host "Installing Visual Studio 2022 Build Tools (MSVC 17.14 + Windows 11 SDK 22621) to $InstallPath ..."
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --accept-package-agreements --accept-source-agreements `
    --override "--wait --passive --norestart --installPath $InstallPath --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.22621 --includeRecommended"
