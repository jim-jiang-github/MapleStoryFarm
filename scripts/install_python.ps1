$ErrorActionPreference = 'Stop'

$pythonVersion = '3.13.12'
$pythonInstall = Join-Path $env:LOCALAPPDATA 'Programs\MapleStoryFarm\Python313'
$managedPython = Join-Path $pythonInstall 'python.exe'
$installerPath = Join-Path $env:TEMP "python-$pythonVersion-amd64.exe"
$downloadUrl = "https://www.python.org/ftp/python/$pythonVersion/python-$pythonVersion-amd64.exe"
$venvPath = Join-Path $pythonInstall 'venv'
$venvPython = Join-Path $venvPath 'Scripts\python.exe'

try {
    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'This installer requires 64-bit Windows.'
    }

    if (-not (Test-Path $managedPython)) {
        Write-Host "Downloading Python $pythonVersion from python.org..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri $downloadUrl -OutFile $installerPath

        Write-Host 'Installing Python for the current Windows user...'
        $installerArgs = @(
            '/quiet'
            'InstallAllUsers=0'
            'PrependPath=0'
            'Include_launcher=0'
            'Include_test=0'
            'Include_pip=1'
            "TargetDir=$pythonInstall"
        )
        $installerProcess = Start-Process -FilePath $installerPath -ArgumentList $installerArgs -Wait -PassThru
        if ($installerProcess.ExitCode -notin @(0, 3010)) {
            throw "Python installer exited with code $($installerProcess.ExitCode)."
        }
        if (-not (Test-Path $managedPython)) {
            throw "Python was not found at the expected path: $managedPython"
        }
    } else {
        Write-Host "Using existing managed Python at $managedPython"
    }

    Write-Host 'Creating or updating the project virtual environment...'
    if (Test-Path $venvPath) {
        & $managedPython -m venv --upgrade $venvPath
    } else {
        & $managedPython -m venv $venvPath
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Creating the virtual environment failed with code $LASTEXITCODE."
    }

    Write-Host 'Installing runtime dependencies...'
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        throw "Updating pip failed with code $LASTEXITCODE."
    }
    & $venvPython -m pip install mss opencv-python fastapi uvicorn pywin32 numpy scipy ultralytics openvino pyserial
    if ($LASTEXITCODE -ne 0) {
        throw "Installing runtime dependencies failed with code $LASTEXITCODE."
    }

    & $venvPython -c "import cv2, fastapi, mss, numpy, openvino, scipy, ultralytics, uvicorn, win32gui, sys; print('Python ' + sys.version.split()[0] + ' environment is ready.')"
    if ($LASTEXITCODE -ne 0) {
        throw 'The installed environment did not pass its import check.'
    }
    Write-Host "Environment ready: $venvPath"
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if (Test-Path $installerPath) {
        Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
    }
}
