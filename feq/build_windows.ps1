# One-command Windows 10/11 setup & launcher for Qwen4-35b-a3b-Anywhere
# Usage (PowerShell):
#   .\engine\build_windows.ps1              # Core ~29.6 GiB multimodal weights, builds .exe, runs autotune, starts chat
#   .\engine\build_windows.ps1 -Full        # Also downloads optional 15.2 GiB exact Q4_256 experts
#   .\engine\build_windows.ps1 -Nvq2f68     # Also downloads optional 8.0 GiB FEQ-NVQ2F-68 vpshufb experts (10.70 dB, 2.0-2.6x faster MoE!)
#   .\engine\build_windows.ps1 -Rvq92       # Also downloads optional 10.8 GiB RVQ92_sym10 experts (13.72 dB, 16 GiB RAM!)
#   .\engine\build_windows.ps1 -NoChat      # Build + download only
#   .\engine\build_windows.ps1 -UseCuda     # Force CUDA backend if nvcc is installed
param(
    [switch]$Full,
    [switch]$Nvq2f68,
    [switch]$Rvq92,
    [switch]$NoChat,
    [switch]$UseCuda,
    [string]$WeightsDir = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
if (-not $WeightsDir) {
    $WeightsDir = if ($env:QWEN4_ANYWHERE_DIR) { $env:QWEN4_ANYWHERE_DIR } else { Join-Path $RootDir "weights" }
}
$RepoId = if ($env:HF_REPO_ID) { $env:HF_REPO_ID } else { "TheAiCollectiveART/Qwen4-35b-a3b-Anywhere" }

Write-Host "==> Qwen4-35b-a3b-Anywhere Windows builder ($env:PROCESSOR_ARCHITECTURE)"

$Core = @(
    "$ScriptDir\qmxy_kernels.c",
    "$ScriptDir\qmxy_ops.c",
    "$ScriptDir\qmxy_vision.c"
)
$GpuObj = "$ScriptDir\qmxy_gpu_stub.obj"
$ExtraLibs = @("psapi.lib")

# Optional NVIDIA CUDA auto-detect (note: nvcc outputs MSVC-ABI .obj, so run from a
# Visual Studio Developer PowerShell with cl.exe when linking -UseCuda!)
$Nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if ($UseCuda -or $Nvcc) {
    if (-not $Nvcc) { throw "-UseCuda specified, but nvcc was not found on PATH." }
    Write-Host "==> Building NVIDIA CUDA backend (use MSVC cl.exe Developer PowerShell for best link compatibility)..."
    & nvcc -O3 -c "$ScriptDir\qmxy_gpu_cuda.cu" -o "$ScriptDir\qmxy_gpu_cuda.obj"
    $GpuObj = "$ScriptDir\qmxy_gpu_cuda.obj"
    $ExtraLibs += "cudart.lib"
}

$Clang = Get-Command clang -ErrorAction SilentlyContinue
$Gcc = Get-Command gcc -ErrorAction SilentlyContinue
$Cl = Get-Command cl -ErrorAction SilentlyContinue

if ($Clang) {
    Write-Host "==> Compiling with clang..."
    $Simd = if ($env:PROCESSOR_ARCHITECTURE -match "ARM64") { "-march=armv8-a+fp+simd" } else { "-mavx2 -mfma -mf16c" }
    $GpuSrc = if ($UseCuda -or $Nvcc) { $GpuObj } else { "$ScriptDir\qmxy_gpu_stub.c" }
    $SimdArr = $Simd.Split(" ")
    & clang -O3 -std=c11 @SimdArr -I"$ScriptDir" "$ScriptDir\qmxy_qwen4_256.c" @Core $GpuSrc -o "$ScriptDir\qmxy_qwen4_256.exe" -lpsapi -lm
    & clang -O3 -std=c11 @SimdArr -I"$ScriptDir" "$ScriptDir\qmxy_tune.c" @Core $GpuSrc -o "$ScriptDir\qmxy_tune.exe" -lpsapi -lm
} elseif ($Gcc) {
    Write-Host "==> Compiling with MinGW gcc..."
    $Simd = if ($env:PROCESSOR_ARCHITECTURE -match "ARM64") { @("-march=armv8-a+fp+simd") } else { @("-mavx2", "-mfma", "-mf16c") }
    $GpuSrc = if ($UseCuda -or $Nvcc) { $GpuObj } else { "$ScriptDir\qmxy_gpu_stub.c" }
    & gcc -O3 -std=c11 @Simd -I"$ScriptDir" "$ScriptDir\qmxy_qwen4_256.c" @Core $GpuSrc -o "$ScriptDir\qmxy_qwen4_256.exe" -lpsapi -lm
    & gcc -O3 -std=c11 @Simd -I"$ScriptDir" "$ScriptDir\qmxy_tune.c" @Core $GpuSrc -o "$ScriptDir\qmxy_tune.exe" -lpsapi -lm
} elseif ($Cl) {
    Write-Host "==> Compiling with MSVC cl.exe..."
    if (-not ($UseCuda -or $Nvcc)) {
        & cl /nologo /O2 /std:c11 /experimental:c11atomics /c "$ScriptDir\qmxy_gpu_stub.c" /Fo:"$GpuObj"
    }
    $Arch = if ($env:PROCESSOR_ARCHITECTURE -match "ARM64") { @() } else { @("/arch:AVX2") }
    & cl /nologo /O2 /std:c11 /experimental:c11atomics /D_CRT_SECURE_NO_WARNINGS @Arch /I"$ScriptDir" "$ScriptDir\qmxy_qwen4_256.c" @Core $GpuObj /Fe:"$ScriptDir\qmxy_qwen4_256.exe" /link @ExtraLibs
    & cl /nologo /O2 /std:c11 /experimental:c11atomics /D_CRT_SECURE_NO_WARNINGS @Arch /I"$ScriptDir" "$ScriptDir\qmxy_tune.c" @Core $GpuObj /Fe:"$ScriptDir\qmxy_tune.exe" /link @ExtraLibs
} else {
    throw "No C compiler found. Install MSYS2 (clang/gcc), LLVM clang, or Visual Studio Build Tools (cl.exe)."
}

# Python + resumable weight download (download_weights.py auto-installs huggingface_hub)
$Py = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { "python3" }
$DlArgs = @("$ScriptDir\download_weights.py", "--repo-id", $RepoId, "--weights-dir", $WeightsDir)
if ($Full) { $DlArgs += "--full" }
if ($Nvq2f68) { $DlArgs += "--nvq2f68" }
if ($Rvq92) { $DlArgs += "--rvq92" }
& $Py @DlArgs
if ($LASTEXITCODE -ne 0) { throw "Weight download failed (exit $LASTEXITCODE). Re-run to resume." }

# Run cached startup microbenchmark sweep
& $Py "$ScriptDir\autotune.py" --weights-dir $WeightsDir --retune

if (-not $NoChat) {
    & $Py "$ScriptDir\chat_qwen4.py" --weights-dir $WeightsDir
}
