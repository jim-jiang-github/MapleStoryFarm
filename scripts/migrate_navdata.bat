@echo off
setlocal EnableExtensions
title Migrate MapleStoryFarm mapdata to navdata

rem Defaults to the folder containing this batch file when it has mapdata,
rem otherwise falls back to %APPDATA%\MapleStoryFarm\resources.
rem Copy this file into the resources folder for double-click migration.
rem Drag another extracted "resources" folder onto this file, or pass its path as arg 1.
rem Optional arg 2: --dry-run
rem Set MIGRATE_NO_PAUSE=1 for unattended runs.

set "MIGRATE_SELF=%~f0"
set "MIGRATE_RESOURCES="
set "MIGRATE_DRY_RUN="

if not "%~1"=="" set "MIGRATE_RESOURCES=%~1"
if /i "%~1"=="--dry-run" (
    set "MIGRATE_RESOURCES="
    set "MIGRATE_DRY_RUN=1"
)
if /i "%~2"=="--dry-run" set "MIGRATE_DRY_RUN=1"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$raw = Get-Content -LiteralPath $env:MIGRATE_SELF -Raw -Encoding UTF8; $marker = '#__PS_' + 'BEGIN__'; $index = $raw.LastIndexOf($marker); if ($index -lt 0) { throw 'embedded PowerShell script marker missing' }; & ([scriptblock]::Create($raw.Substring($index + $marker.Length)))"
set "MIGRATE_RC=%ERRORLEVEL%"

if /i not "%MIGRATE_NO_PAUSE%"=="1" (
    echo.
    pause
)
exit /b %MIGRATE_RC%

#__PS_BEGIN__
$ErrorActionPreference = 'Stop'

function Test-UsableFile {
    param([string]$PathValue)
    try {
        if (-not [IO.File]::Exists($PathValue)) { return $false }
        return ([IO.FileInfo]::new($PathValue).Length -gt 0)
    } catch {
        return $false
    }
}

function Test-IsReparsePoint {
    param([string]$PathValue)
    try {
        $attributes = [IO.File]::GetAttributes($PathValue)
        return (($attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)
    } catch {
        return $false
    }
}

function Get-DictionaryValue {
    param($Dictionary, [string]$Key)
    if ($null -eq $Dictionary) { return $null }
    if ($Dictionary -isnot [System.Collections.IDictionary]) { return $null }
    if ($Dictionary.ContainsKey($Key)) { return $Dictionary[$Key] }
    return $null
}

function ConvertTo-FiniteDouble {
    param($Value)
    if ($null -eq $Value) { return $null }
    $text = [Convert]::ToString($Value, [Globalization.CultureInfo]::InvariantCulture)
    $parsed = 0.0
    if (-not [double]::TryParse(
            $text,
            [Globalization.NumberStyles]::Float,
            [Globalization.CultureInfo]::InvariantCulture,
            [ref]$parsed)) {
        return $null
    }
    if ([double]::IsNaN($parsed) -or [double]::IsInfinity($parsed)) { return $null }
    return $parsed
}

function Resolve-SafeRelativeFile {
    param([string]$BaseDirectory, [string]$RelativePath)
    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $null }
    $normalized = $RelativePath.Replace('\', '/')
    if ($normalized.StartsWith('/') -or $normalized -match '^[A-Za-z]:') { return $null }
    foreach ($part in $normalized.Split('/')) {
        if ($part -eq '..') { return $null }
    }
    try {
        $base = [IO.Path]::GetFullPath($BaseDirectory)
        $candidate = [IO.Path]::GetFullPath(
            [IO.Path]::Combine($base, $normalized.Replace('/', '\')))
        $prefix = $base.TrimEnd('\') + '\'
        if (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            return $null
        }
        if (-not (Test-UsableFile $candidate)) { return $null }
        return $candidate
    } catch {
        return $null
    }
}

function Test-SameFile {
    param([string]$LeftPath, [string]$RightPath)
    $leftStream = $null
    $rightStream = $null
    $sha = $null
    try {
        $leftStream = [IO.File]::Open(
            $LeftPath,
            [IO.FileMode]::Open,
            [IO.FileAccess]::Read,
            [IO.FileShare]::ReadWrite)
        $rightStream = [IO.File]::Open(
            $RightPath,
            [IO.FileMode]::Open,
            [IO.FileAccess]::Read,
            [IO.FileShare]::ReadWrite)
        if ($leftStream.Length -ne $rightStream.Length) { return $false }
        $sha = [Security.Cryptography.SHA256]::Create()
        $leftHash = $sha.ComputeHash($leftStream)
        $sha.Initialize()
        $rightHash = $sha.ComputeHash($rightStream)
        for ($index = 0; $index -lt $leftHash.Length; $index++) {
            if ($leftHash[$index] -ne $rightHash[$index]) { return $false }
        }
        return $true
    } catch {
        return $false
    } finally {
        if ($null -ne $sha) { $sha.Dispose() }
        if ($null -ne $leftStream) { $leftStream.Dispose() }
        if ($null -ne $rightStream) { $rightStream.Dispose() }
    }
}

function Resolve-ResourceRoot {
    param([string]$Requested)
    if (-not [string]::IsNullOrWhiteSpace($Requested)) {
        $path = [IO.Path]::GetFullPath($Requested)
        if ([IO.File]::Exists($path)) {
            throw "Expected an extracted resources folder, got a file: $path. Extract the zip first."
        }
        if (-not [IO.Directory]::Exists($path)) {
            throw "Resources folder does not exist: $path"
        }
        if ([IO.Directory]::Exists((Join-Path $path 'mapdata'))) { return $path }
        $nested = Join-Path $path 'resources'
        if ([IO.Directory]::Exists((Join-Path $nested 'mapdata'))) { return $nested }
        if ((Split-Path -Leaf $path) -ieq 'mapdata') {
            $parent = Split-Path -Parent $path
            if ($parent -and [IO.Directory]::Exists((Join-Path $parent 'mapdata'))) {
                return $parent
            }
        }
        throw "mapdata folder not found under: $path"
    }

    if ($env:MIGRATE_SELF) {
        $scriptDirectory = Split-Path -Parent $env:MIGRATE_SELF
        if ($scriptDirectory -and
                [IO.Directory]::Exists((Join-Path $scriptDirectory 'mapdata'))) {
            return $scriptDirectory
        }
        if ($scriptDirectory) {
            $nested = Join-Path $scriptDirectory 'resources'
            if ([IO.Directory]::Exists((Join-Path $nested 'mapdata'))) {
                return $nested
            }
        }
    }

    $candidates = @()
    if ($env:MAPLE_DATA_DIR) {
        $base = [IO.Path]::GetFullPath($env:MAPLE_DATA_DIR)
        $candidates += (Join-Path $base 'resources')
        $candidates += $base
    }
    if ($env:APPDATA) {
        $base = Join-Path $env:APPDATA 'MapleStoryFarm'
        $candidates += (Join-Path $base 'resources')
        $candidates += $base
    }
    foreach ($candidate in $candidates) {
        if ($candidate -and [IO.Directory]::Exists((Join-Path $candidate 'mapdata'))) {
            return $candidate
        }
    }
    if ($env:APPDATA) {
        $default = Join-Path $env:APPDATA 'MapleStoryFarm\resources'
        if ([IO.Directory]::Exists($default)) {
            throw "mapdata folder not found under: $default"
        }
    }
    throw 'MapleStoryFarm resources folder not found. Pass the extracted resources folder as the first argument.'
}

function Read-Annotations {
    param([string]$PathValue)
    try {
        $text = [IO.File]::ReadAllText($PathValue, $script:Utf8NoBom)
        $value = $script:Serializer.DeserializeObject($text)
        if ($value -is [System.Collections.IDictionary]) { return $value }
        return $null
    } catch {
        return $null
    }
}

function Get-BboxFromAnnotations {
    param($Annotations)
    $coord = Get-DictionaryValue $Annotations 'coord'
    $text = Get-DictionaryValue $coord 'world_to_minimap'
    if ($text -isnot [string]) { return @(0.0, 0.0) }
    $match = [regex]::Match(
        $text,
        '\)\s*\*\s*\([^)]*\)\s*-\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)')
    if (-not $match.Success) { return @(0.0, 0.0) }
    $bx = ConvertTo-FiniteDouble $match.Groups[1].Value
    $by = ConvertTo-FiniteDouble $match.Groups[2].Value
    if ($null -eq $bx -or $null -eq $by) { return @(0.0, 0.0) }
    return @([double]$bx, [double]$by)
}

function New-MinimapPayloadJson {
    param([string]$MapDirectory, $Annotations, [string]$MapId)
    $rawMeta = Get-DictionaryValue $Annotations 'minimap'
    if ($rawMeta -isnot [System.Collections.IDictionary]) { return $null }

    $meta = New-Object 'System.Collections.Generic.Dictionary[string,object]'
    foreach ($entry in $rawMeta.GetEnumerator()) {
        $meta[[string]$entry.Key] = $entry.Value
    }
    if (-not $meta.ContainsKey('sx')) { $meta['sx'] = 1.0 }
    if (-not $meta.ContainsKey('sy')) { $meta['sy'] = 1.0 }

    foreach ($key in @('w', 'h', 'sx', 'sy', 'center_x', 'center_y', 'scale')) {
        $numeric = ConvertTo-FiniteDouble (Get-DictionaryValue $meta $key)
        if ($null -eq $numeric) { return $null }
        $meta[$key] = [double]$numeric
    }
    foreach ($key in @('w', 'h', 'sx', 'sy', 'scale')) {
        if ([double]$meta[$key] -le 0.0) { return $null }
    }

    $relative = Get-DictionaryValue $meta 'file'
    if ($null -eq $relative) { return $null }
    if ($null -eq (Resolve-SafeRelativeFile $MapDirectory ([string]$relative))) {
        return $null
    }

    $bbox = Get-BboxFromAnnotations $Annotations
    if (-not $meta.ContainsKey('bbox_x')) { $meta['bbox_x'] = [double]$bbox[0] }
    if (-not $meta.ContainsKey('bbox_y')) { $meta['bbox_y'] = [double]$bbox[1] }
    if (-not $meta.ContainsKey('map_id')) { $meta['map_id'] = $MapId }

    $annotationName = Get-DictionaryValue $Annotations 'name'
    $metaName = Get-DictionaryValue $meta 'name'
    if ($annotationName -and -not $metaName) { $meta['name'] = $annotationName }

    return $script:Serializer.Serialize($meta)
}

function Get-NavigationFiles {
    param([string]$Directory)
    $annotations = Join-Path $Directory 'annotations.json'
    if (-not (Test-UsableFile $annotations)) { return $null }
    $fullmap = Join-Path $Directory 'fullmap.png'
    if (-not (Test-UsableFile $fullmap)) {
        $fullmap = Join-Path $Directory 'fullmap_nobg.png'
        if (-not (Test-UsableFile $fullmap)) { return $null }
    }
    return [pscustomobject]@{
        Annotations = $annotations
        Fullmap = $fullmap
    }
}

try {
    Add-Type -AssemblyName System.Web.Extensions -ErrorAction Stop
    $script:Serializer = New-Object System.Web.Script.Serialization.JavaScriptSerializer
    $script:Serializer.MaxJsonLength = [int]::MaxValue
    $script:Serializer.RecursionLimit = 100
    $script:Utf8NoBom = New-Object System.Text.UTF8Encoding -ArgumentList @($false)

    $resourceRoot = Resolve-ResourceRoot $env:MIGRATE_RESOURCES
    $mapdataRoot = Join-Path $resourceRoot 'mapdata'
    $navdataRoot = Join-Path $resourceRoot 'navdata'
    $dryRun = ($env:MIGRATE_DRY_RUN -eq '1')

    if ([IO.File]::Exists($navdataRoot)) {
        throw "navdata must be a directory: $navdataRoot"
    }
    if ([IO.Directory]::Exists($navdataRoot) -and (Test-IsReparsePoint $navdataRoot)) {
        throw "navdata must not be a symlink or junction: $navdataRoot"
    }

    $mapDirectories = @(Get-ChildItem -LiteralPath $mapdataRoot -Directory | Sort-Object Name)
    $total = $mapDirectories.Count
    $migrated = 0
    $wouldMigrate = 0
    $alreadySplit = 0
    $skipped = 0
    $failed = 0
    $scanned = 0

    foreach ($mapDirectory in $mapDirectories) {
        $scanned++
        $mapName = $mapDirectory.Name
        $mapPath = $mapDirectory.FullName
        try {
            if (Test-IsReparsePoint $mapPath) {
                $skipped++
                continue
            }

            $sourcePair = Get-NavigationFiles $mapPath
            $targetPath = Join-Path $navdataRoot $mapName
            $targetPair = if ([IO.Directory]::Exists($targetPath)) {
                Get-NavigationFiles $targetPath
            } else {
                $null
            }

            if ($null -eq $sourcePair) {
                if ($null -ne $targetPair) {
                    $leftovers = @()
                    foreach ($name in @('annotations.json', 'fullmap.png', 'fullmap_nobg.png')) {
                        $leftover = Join-Path $mapPath $name
                        if (-not [IO.File]::Exists($leftover)) { continue }
                        $matchingTarget = Join-Path $targetPath $name
                        if (-not [IO.File]::Exists($matchingTarget)) { continue }
                        if (-not (Test-SameFile $leftover $matchingTarget)) {
                            throw "leftover source file conflicts with navdata: $leftover"
                        }
                        $leftovers += $leftover
                    }
                    if (-not $dryRun) {
                        foreach ($leftover in $leftovers) {
                            [IO.File]::Delete($leftover)
                        }
                    }
                    $alreadySplit++
                } else {
                    $skipped++
                }
                continue
            }

            if ([IO.File]::Exists($targetPath)) {
                throw "navdata target is a file: $targetPath"
            }
            if ([IO.Directory]::Exists($targetPath) -and (Test-IsReparsePoint $targetPath)) {
                throw "navdata target must not be a symlink or junction: $targetPath"
            }

            $annotations = Read-Annotations $sourcePair.Annotations
            if ($null -eq $annotations) {
                throw 'annotations.json is not a valid JSON object'
            }

            $miniPath = Join-Path $mapPath 'minimap.json'
            if ([IO.Directory]::Exists($miniPath)) {
                throw "minimap.json is a directory: $miniPath"
            }
            $miniJson = $null
            if ([IO.File]::Exists($miniPath)) {
                if (-not (Test-UsableFile $miniPath)) {
                    throw "minimap.json is empty: $miniPath"
                }
            } else {
                $miniJson = New-MinimapPayloadJson $mapPath $annotations $mapName
                if ($null -eq $miniJson) {
                    $hasBasicMinimap = (Test-UsableFile (Join-Path $mapPath 'minimap.png')) -or
                        (Test-UsableFile (Join-Path $mapPath 'minimap_mask.png'))
                    if ($hasBasicMinimap) {
                        throw 'cannot build minimap.json from annotations.json (missing or invalid minimap metadata)'
                    }
                }
            }

            $copyPairs = @(
                [pscustomobject]@{
                    Source = $sourcePair.Annotations
                    Target = Join-Path $targetPath 'annotations.json'
                },
                [pscustomobject]@{
                    Source = $sourcePair.Fullmap
                    Target = Join-Path $targetPath ([IO.Path]::GetFileName($sourcePair.Fullmap))
                }
            )
            foreach ($copyPair in $copyPairs) {
                if ([IO.Directory]::Exists($copyPair.Target)) {
                    throw "navdata target is a directory: $($copyPair.Target)"
                }
                if ([IO.File]::Exists($copyPair.Target) -and
                        -not (Test-SameFile $copyPair.Source $copyPair.Target)) {
                    throw "target file conflict, source kept: $($copyPair.Target)"
                }
            }

            if ($dryRun) {
                $wouldMigrate++
                continue
            }

            [IO.Directory]::CreateDirectory($targetPath) | Out-Null
            $createdTargets = @()
            $createdMini = $null
            $deleteStarted = $false
            try {
                foreach ($copyPair in $copyPairs) {
                    if (-not [IO.File]::Exists($copyPair.Target)) {
                        [IO.File]::Copy($copyPair.Source, $copyPair.Target, $false)
                        $createdTargets += $copyPair.Target
                    }
                    $sourceLength = [IO.FileInfo]::new($copyPair.Source).Length
                    $targetLength = [IO.FileInfo]::new($copyPair.Target).Length
                    if ($sourceLength -ne $targetLength -or $targetLength -le 0) {
                        throw "copy verification failed: $($copyPair.Target)"
                    }
                }

                if ($null -ne $miniJson) {
                    $bytes = $script:Utf8NoBom.GetBytes($miniJson + [Environment]::NewLine)
                    $stream = [IO.File]::Open(
                        $miniPath,
                        [IO.FileMode]::CreateNew,
                        [IO.FileAccess]::Write,
                        [IO.FileShare]::None)
                    try {
                        $stream.Write($bytes, 0, $bytes.Length)
                    } finally {
                        $stream.Dispose()
                    }
                    $createdMini = $miniPath
                }

                $deleteStarted = $true
                [IO.File]::Delete($sourcePair.Annotations)
                [IO.File]::Delete($sourcePair.Fullmap)
            } catch {
                if (-not $deleteStarted) {
                    if ($createdMini -and [IO.File]::Exists($createdMini)) {
                        [IO.File]::Delete($createdMini)
                    }
                    foreach ($created in $createdTargets) {
                        if ([IO.File]::Exists($created)) { [IO.File]::Delete($created) }
                    }
                }
                throw
            }

            $migrated++
        } catch {
            $failed++
            Write-Host ("[FAIL] {0}: {1}" -f $mapName, $_.Exception.Message) -ForegroundColor Red
        }

        if (($scanned % 100) -eq 0 -or $scanned -eq $total) {
            Write-Host ("[progress] {0}/{1}" -f $scanned, $total)
        }
    }

    Write-Host ''
    Write-Host ("Resource root : {0}" -f $resourceRoot)
    if ($dryRun) {
        Write-Host 'Mode          : dry-run (no files changed)'
        Write-Host ("Would migrate : {0}" -f $wouldMigrate)
    } else {
        Write-Host ("Migrated now  : {0}" -f $migrated)
    }
    Write-Host ("Already split : {0}" -f $alreadySplit)
    Write-Host ("Skipped       : {0}" -f $skipped)
    Write-Host ("Failed        : {0}" -f $failed)
    if ($failed -gt 0) {
        Write-Host 'Some maps were left untouched. Fix the errors above and run again.'
        exit 1
    }
    exit 0
} catch {
    Write-Host ("[ERROR] {0}" -f $_.Exception.Message) -ForegroundColor Red
    exit 1
}
