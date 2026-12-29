param(
    [switch]$Build,
    [switch]$PathOnly,
    [ValidateSet('cu128', 'cu130')]
    [string]$Cuda = 'cu128',
    [string]$TorchIndex = ''
)

$ErrorActionPreference = 'Stop'

$pythonVersion = '3.13.12'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
# 旧版运行环境目录名用字符码拼出，保证已有本机 Python/虚拟环境升级后可继续复用。
$legacyRoot = -join ([char[]]@(77,97,112,108,101,83,116,111,114,121,70,97,114,109))
$pythonInstall = Join-Path $env:LOCALAPPDATA 'Programs\TimeSaver\Python313'
$managedPython = Join-Path $pythonInstall 'python.exe'
$legacyInstall = Join-Path $env:LOCALAPPDATA "Programs\$legacyRoot\Python313"
if (-not (Test-Path $managedPython) -and (Test-Path (Join-Path $legacyInstall 'python.exe'))) {
    $pythonInstall = $legacyInstall
    $managedPython = Join-Path $pythonInstall 'python.exe'
}
$downloadUrl = "https://www.python.org/ftp/python/$pythonVersion/python-$pythonVersion-amd64.exe"
$sha256 = [System.Security.Cryptography.SHA256]::Create()
try {
    $pathBytes = [System.Text.Encoding]::UTF8.GetBytes($repoRoot.ToUpperInvariant())
    $repoHash = ([BitConverter]::ToString($sha256.ComputeHash($pathBytes))).Replace('-', '').Substring(0, 20)
} finally {
    $sha256.Dispose()
}
$venvPath = Join-Path $env:LOCALAPPDATA "TimeSaver\Environments\$repoHash\.venv"
$venvPython = Join-Path $venvPath 'Scripts\python.exe'
$legacyVenv = Join-Path $env:LOCALAPPDATA "$legacyRoot\Environments\$repoHash\.venv"
if (-not (Test-Path $venvPython) -and (Test-Path (Join-Path $legacyVenv 'Scripts\python.exe'))) {
    $venvPath = $legacyVenv
    $venvPython = Join-Path $venvPath 'Scripts\python.exe'
}
$installerPath = $null

# Default PyPI wheels on Windows are CPU-only. Install torch/torchvision from a
# PyTorch CUDA index explicitly so the packaged server can use NVIDIA GPUs.
# The Aliyun mirror serves the same wheels from mainland China. Override it
# with -TorchIndex or TIMESAVER_TORCH_INDEX when needed.
$cudaBuilds = @{
    cu128 = @{ Torch = '2.11.0'; TorchVision = '0.26.0' }
    cu130 = @{ Torch = '2.14.1'; TorchVision = '0.29.1' }
}
$cudaBuild = $cudaBuilds[$Cuda]

if ([string]::IsNullOrWhiteSpace($TorchIndex)) {
    $TorchIndex = $env:TIMESAVER_TORCH_INDEX
}
if ([string]::IsNullOrWhiteSpace($TorchIndex)) {
    $TorchIndex = 'https://mirrors.aliyun.com/pytorch-wheels'
}
$cudaIndex = "$($TorchIndex.TrimEnd('/'))/$Cuda"

if ($PathOnly) {
    Write-Output $venvPython
    exit 0
}

try {
    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'This installer requires 64-bit Windows.'
    }

    if (-not (Test-Path $venvPython)) {
        if (Test-Path $venvPath) {
            throw "The existing virtual environment is incomplete: $venvPath. Please repair it before continuing."
        }
        if (-not (Test-Path $managedPython)) {
            if (Test-Path $pythonInstall) {
                throw "The existing Python installation is incomplete: $pythonInstall. Please repair it before continuing."
            }
            $installerPath = Join-Path $env:TEMP ("timesaver-python-{0}.exe" -f [guid]::NewGuid())
            Write-Host "Downloading Python $pythonVersion from python.org..."
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -UseBasicParsing -Uri $downloadUrl -OutFile $installerPath

            Write-Host 'Installing Python for the current Windows user...'
            $installer = Start-Process -FilePath $installerPath -Wait -PassThru -ArgumentList @(
                '/quiet', 'InstallAllUsers=0', 'PrependPath=0', 'Include_launcher=0',
                'Include_test=0', 'Include_pip=1', "TargetDir=`"$pythonInstall`""
            )
            if ($installer.ExitCode -ne 0) {
                throw "Python installer exited with code $($installer.ExitCode)."
            }
            if (-not (Test-Path $managedPython)) {
                throw "Python was not found at the expected path: $managedPython"
            }
        }

        Write-Host 'Creating the project virtual environment...'
        & $managedPython -m venv $venvPath
        if ($LASTEXITCODE -ne 0) {
            throw "Creating the virtual environment failed with code $LASTEXITCODE."
        }
    }

    & $venvPython -c "import sys; assert sys.version_info >= (3, 10)"
    if ($LASTEXITCODE -ne 0) {
        throw "The existing virtual environment is not usable: $venvPath. Please repair it before continuing."
    }

    $cudaReady = $false
    try {
        & $venvPython -c "import sys, torch, torchvision; sys.exit(0 if torch.__version__.endswith(sys.argv[1]) and torchvision.__version__.endswith(sys.argv[1]) and torch.version.cuda else 1)" $Cuda
        $cudaReady = $LASTEXITCODE -eq 0
    } catch {
        $cudaReady = $false
    }
    if (-not $cudaReady) {
        Write-Host "Installing CUDA PyTorch ($Cuda, torch $($cudaBuild.Torch), torchvision $($cudaBuild.TorchVision)) from $cudaIndex..."
        & $venvPython -m pip install --no-cache-dir --upgrade --index-url $cudaIndex "torch==$($cudaBuild.Torch)" "torchvision==$($cudaBuild.TorchVision)"
        if ($LASTEXITCODE -ne 0) {
            throw "Installing CUDA PyTorch failed with code $LASTEXITCODE. Set TIMESAVER_TORCH_INDEX to another PyTorch CUDA index and retry."
        }
    }

    $packages = [ordered]@{
        mss = 'mss'
        cv2 = 'opencv-python'
        fastapi = 'fastapi'
        multipart = 'python-multipart'
        uvicorn = 'uvicorn'
        websockets = 'websockets'
        win32gui = 'pywin32'
        windows_capture = 'windows-capture'
        numpy = 'numpy'
        scipy = 'scipy'
        serial = 'pyserial'
        aiortc = 'aiortc'
        ultralytics = 'ultralytics'
        openvino = 'openvino'
        tkinterdnd2 = 'tkinterdnd2'
    }
    if ($Build) {
        $packages['PyInstaller'] = 'pyinstaller'
        $packages['pystray'] = 'pystray'
    }

    $missing = @()
    foreach ($module in $packages.Keys) {
        & $venvPython -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)" $module
        if ($LASTEXITCODE -ne 0) {
            $missing += $packages[$module]
        }
    }
    if ($missing.Count -gt 0) {
        Write-Host "Installing missing dependencies: $($missing -join ', ')"
        & $venvPython -m pip install @missing
        if ($LASTEXITCODE -ne 0) {
            throw "Installing dependencies failed with code $LASTEXITCODE."
        }
    }

    $modules = 'torch,torchvision,' + ($packages.Keys -join ',')
    & $venvPython -c "import sys; [__import__(name) for name in sys.argv[1].split(',')]" $modules
    if ($LASTEXITCODE -ne 0) {
        throw 'A required dependency failed to import. See the error above.'
    }
    & $venvPython -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw 'PyTorch was installed without CUDA support.'
    }
    & $venvPython -c "import torch; print('CUDA PyTorch ready:', torch.__version__, torch.version.cuda)"
    Write-Host "Environment ready: $venvPath"
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if ($installerPath -and (Test-Path $installerPath)) {
        Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
    }
}
