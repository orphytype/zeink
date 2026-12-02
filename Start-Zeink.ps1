[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,

    [ValidateRange(1024, 493440)]
    [int]$Context = 200000,

    # 0 = let zeink auto-detect the real B580 WDDM budget (~10,650 MiB).
    [ValidateRange(0, 16384)]
    [int]$VramCap = 0,

    [string]$HostAddr = '127.0.0.1',

    [string]$Model,

    [switch]$NoZeink,
    [switch]$OraModel,
    [switch]$Iq2sModel,
    [switch]$MidModel,
    [switch]$QualityModel,
    [switch]$NoDraft,
    [switch]$NoDraftTree,
    [switch]$Fast,
    [switch]$Slow,
    [switch]$Exact,
    [switch]$LoopCD,
    [switch]$TurboFast,
    [switch]$SparseKv,
    [switch]$NoTurboFast,
    [switch]$NoSparseKv,
    [switch]$NoVision,
    [switch]$Help,
    [switch]$DryRun,

    # Anything else goes straight to zeink.exe (e.g. --info, --bench-decode).
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'

# Level Zero / WDDM large-allocation unlock for Battlemage. Without these the
# driver caps a single device allocation far below the real 12 GB budget.
$env:NEOReadDebugKeys = "1"
$env:OverrideMaxMemAllocSize = "4294967295"
$env:ZE_FLAT_DEVICE_HIERARCHY = "FLAT"

$repo = $PSScriptRoot
$exe = Join-Path $repo 'zig-out\bin\zeink.exe'

function Show-Help {
    @'
Start-Zeink.ps1 - Zeink (Inkling-2-Mini on Intel Arc B580), OpenAI-compatible API.

Usage:
  .\Start-Zeink.cmd
  .\Start-Zeink.ps1 [-Model <path>] [-OraModel | -Iq2sModel | -MidModel | -QualityModel] [-NoZeink]
                    [-NoDraft] [-NoVision] [-Context <n>] [-HostAddr <addr>]
                    [-Port <n>] [-Help] [-DryRun] [zeink CLI flags...]

Launcher options:
  -Model <path>     Explicit model path (.gguf or packed .zeink).
  -OraModel         Ora-2.6bpw profile (default when present, falls back to IQ2_S).
  -Iq2sModel        IQ2_S profile explicitly.
  -MidModel         Q2_K_XL profile.
  -QualityModel     IQ3_S profile.
  -NoZeink          Choose .gguf even when a packed .zeink sibling exists.
  -NoDraft          Disable the DFlash 2 drafter.
  -Fast             Flagship preset (DEFAULT ON): WS3P + L17-Coda 5.0 + WHT-KV4 Sparse.
  -Slow / -Exact    Disable --fast and run unmodified exact 3-pass top-8 dense baseline.
  -LoopCD           Opt in to LoopCD contrastive rescoring (default: OFF).
  -NoVision         Disable the mmproj vision projector.
  -Context <n>      Context length, default 200000.
  -VramCap <MiB>    VRAM ceiling, 0 = auto (~10,650 MiB on B580).
  -HostAddr <addr>  Bind address, default 127.0.0.1.
  -Port <n>         HTTP port, default 8080.
  -Help             Show this text and the resolved launch configuration.
  -DryRun           Print the resolved command line without starting zeink.exe.

All remaining arguments are passed to zeink.exe unchanged, so every CLI flag
works. Examples:
  .\Start-Zeink.ps1 -DryRun --info
  .\Start-Zeink.ps1 --turbo --draft-depth 7
  .\Start-Zeink.ps1 --bench-decode --depth 2048 --temperature 0.7

Model discovery (first existing file wins):
  1. -Model path
  2. $env:ZEINK_MODELS_DIR
  3. .\models
  4. ..\
  5. $env:USERPROFILE\llm

The packed .zeink sibling is preferred over .gguf unless -NoZeink is set.
'@ | Write-Host
}

# Ordered model search paths; an explicit -Model directory is tried first.
$modelDirs = @()
if ($env:ZEINK_MODELS_DIR) { $modelDirs += $env:ZEINK_MODELS_DIR }
$modelDirs += Join-Path $repo 'models'
$modelDirs += Split-Path -Parent $repo
if ($env:USERPROFILE) { $modelDirs += Join-Path $env:USERPROFILE 'llm' }

function Resolve-ModelPath {
    param(
        [string]$Name,
        [string[]]$Dirs,
        [bool]$PreferPacked
    )

    $extension = [IO.Path]::GetExtension($Name)
    if ($extension -ieq '.gguf' -or $extension -ieq '.zeink') {
        $base = [IO.Path]::GetFileNameWithoutExtension($Name)
        $explicitDir = [IO.Path]::GetDirectoryName($Name)
        if ($explicitDir -and -not [IO.Path]::IsPathRooted($explicitDir)) {
            $explicitDir = Join-Path $repo $explicitDir
        }
    } else {
        $base = $Name
        $explicitDir = $null
    }

    $searchDirs = @()
    if ($explicitDir) { $searchDirs += $explicitDir }
    $searchDirs += $Dirs

    $extensions = if ($PreferPacked) { @('.zeink', '.gguf') } else { @('.gguf') }
    foreach ($dir in $searchDirs) {
        if (-not (Test-Path -LiteralPath $dir -PathType Container)) { continue }
        foreach ($ext in $extensions) {
            $candidate = Join-Path $dir "$base$ext"
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return (Resolve-Path -LiteralPath $candidate).ProviderPath
            }
        }
    }
    return $null
}

$profileFlags = @($OraModel, $Iq2sModel, $MidModel, $QualityModel) | Where-Object { $_ }
if ($profileFlags.Count -gt 1) {
    throw 'Use at most one of -OraModel, -Iq2sModel, -MidModel, or -QualityModel.'
}

if ($Model) {
    $modelPath = Resolve-ModelPath -Name $Model -Dirs $modelDirs -PreferPacked (-not $NoZeink)
} elseif ($QualityModel) {
    $modelPath = Resolve-ModelPath -Name 'Inkling-2-Mini-GSQ-RCO-IQ3_S' -Dirs $modelDirs -PreferPacked (-not $NoZeink)
} elseif ($MidModel) {
    $modelPath = Resolve-ModelPath -Name 'Inkling-2-Mini-GSQ-RCO-Q2_K_XL' -Dirs $modelDirs -PreferPacked (-not $NoZeink)
} elseif ($Iq2sModel) {
    $modelPath = Resolve-ModelPath -Name 'Inkling-2-Mini-GSQ-RCO-IQ2_S' -Dirs $modelDirs -PreferPacked (-not $NoZeink)
} elseif ($OraModel) {
    $modelPath = Resolve-ModelPath -Name 'Inkling-2-Mini-Ora-2.6bpw' -Dirs $modelDirs -PreferPacked (-not $NoZeink)
} else {
    $modelPath = Resolve-ModelPath -Name 'Inkling-2-Mini-Ora-2.6bpw' -Dirs $modelDirs -PreferPacked (-not $NoZeink)
    if (-not $modelPath) {
        $modelPath = Resolve-ModelPath -Name 'Inkling-2-Mini-GSQ-RCO-IQ2_S' -Dirs $modelDirs -PreferPacked (-not $NoZeink)
    }
}

# Optional siblings are looked up beside the model first, then in the search dirs.
$modelFolder = if ($modelPath) { Split-Path -Parent $modelPath } else { $modelDirs[0] }
$auxDirs = @($modelFolder) + $modelDirs

$draftPath = $null
if (-not $NoDraft) {
    # Prefer the fast fused-XMX Q8_0 draft; Q6_K is a half-size fallback.
    $draftPath = Resolve-ModelPath -Name 'Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf' -Dirs $auxDirs -PreferPacked $false
    if (-not $draftPath) {
        $draftPath = Resolve-ModelPath -Name 'Inkling-2-Mini-DFlash2-Draft-Q6_K.gguf' -Dirs $auxDirs -PreferPacked $false
    }
}
$mmprojPath = $null
if (-not $NoVision) {
    # Prefer the half-size Q8_0 projector when packed; fall back to BF16
    # (zeink transcodes it to Q8_0 on load).
    $mmprojPath = Resolve-ModelPath -Name 'mmproj-Inkling-2-Mini-Q8_0.gguf' -Dirs $auxDirs -PreferPacked $false
    if (-not $mmprojPath) {
        $mmprojPath = Resolve-ModelPath -Name 'mmproj-Inkling-2-Mini-BF16.gguf' -Dirs $auxDirs -PreferPacked $false
    }
}

$zeinkArgs = @()
if ($modelPath) { $zeinkArgs += @('--model', $modelPath) }
$zeinkArgs += @('--host', $HostAddr, '--port', "$Port", '--context', "$Context")
# Flagship --fast preset by default (WS3P + L17-Coda 5.0 + WHT-KV4 Sparse; LoopCD OFF).
if ($NoDraftTree) { $zeinkArgs += @('--no-draft-tree') }
if ($Slow -or $Exact) {
    $zeinkArgs += @('--slow')
} else {
    $zeinkArgs += @('--fast')
    if ($NoTurboFast) { $zeinkArgs += @('--no-turbo-fast') }
    if ($NoSparseKv) { $zeinkArgs += @('--no-sparse-kv') }
}
if ($LoopCD) { $zeinkArgs += @('--loopcd') }
if ($VramCap -ne 0) { $zeinkArgs += @('--vram-cap', "$VramCap") }

if ($NoVision) {
    # There is no --no-mmproj flag: Zeink's optional vision init is wrapped in
    # `catch null`, so a path that cannot exist cleanly disables vision.
    $zeinkArgs += @('--mmproj', (Join-Path $repo '.zeink-vision-disabled'))
} elseif ($mmprojPath) {
    $zeinkArgs += @('--mmproj', $mmprojPath)
}

if ($NoDraft -or -not $draftPath) {
    $zeinkArgs += '--no-draft'
} else {
    $zeinkArgs += @('--draft', $draftPath)
}

if ($ExtraArgs) { $zeinkArgs += $ExtraArgs }

$modelKind = if ($modelPath -and [IO.Path]::GetExtension($modelPath) -ieq '.zeink') { 'packed .zeink' } else { 'GGUF' }
$modelLine = if ($modelPath) { "$modelPath [$modelKind]" } else { 'NOT FOUND' }
$draftStatus = if ($NoDraft) { 'disabled (-NoDraft)' }
               elseif ($draftPath) { $draftPath }
               else { 'not found (draft disabled)' }
$visionStatus = if ($NoVision) { 'disabled (-NoVision)' }
                elseif ($mmprojPath) { $mmprojPath }
                else { 'not found (vision disabled)' }

if ($Help) { Show-Help }

Write-Host ''
Write-Host '  ZEINK  |  Inkling-2-Mini on Intel Arc B580' -ForegroundColor Cyan
Write-Host '  ----------------------------------------' -ForegroundColor DarkCyan
Write-Host "  Binary    : $exe"
Write-Host "  Model     : $modelLine"
Write-Host "  Draft     : $draftStatus"
Write-Host "  Vision    : $visionStatus"
Write-Host "  Context   : $Context"
Write-Host "  VRAM Cap  : $(if ($VramCap -eq 0) { 'auto (~10650 MiB)' } else { "$VramCap MiB" })"
Write-Host "  Endpoint  : http://${HostAddr}:${Port}/v1"
Write-Host ''

$preview = @($exe) + $zeinkArgs | ForEach-Object {
    if ("$_" -match '\s') { '"' + $_ + '"' } else { "$_" }
}
$commandLine = $preview -join ' '

if ($Help -or $DryRun) {
    Write-Host "  $commandLine"
    Write-Host ''
    if ($DryRun -and -not $Help) { Write-Host '  Dry run - zeink.exe was not started.' }
    return
}

if (-not $modelPath) {
    throw "No model found. Searched: $($modelDirs -join ', ')"
}

Push-Location -LiteralPath $repo
try {
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        $zig = (Get-Command zig.exe -CommandType Application -ErrorAction SilentlyContinue).Source
        if (-not $zig) {
            $zig = Get-ChildItem -LiteralPath (Join-Path $repo '.toolchain') -Directory -Filter 'zig-*' -ErrorAction SilentlyContinue |
                ForEach-Object { Join-Path $_.FullName 'zig.exe' } |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
                Select-Object -First 1
        }
        if (-not $zig) {
            throw 'zeink.exe is missing and Zig was not found on PATH or under .toolchain\zig-*\zig.exe.'
        }
        Write-Host "  Building zeink.exe: $zig build install -Doptimize=ReleaseFast" -ForegroundColor Yellow
        & $zig build install -Doptimize=ReleaseFast
        if ($LASTEXITCODE -ne 0) { throw "zig build install failed with exit code $LASTEXITCODE." }
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Build succeeded but $exe is missing." }
    }

    & $exe @zeinkArgs
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq -1073741510) { return } # Ctrl+C / console close
    if ($exitCode -ne 0) { throw "zeink.exe exited with code $exitCode." }
} finally {
    Pop-Location
}
