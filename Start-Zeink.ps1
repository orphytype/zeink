[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('Serve', 'Debug', 'Turbo', 'Exact', 'Check', 'Bench', 'Pack')]
    [string]$Mode = 'Serve',

    # 'Q2XlAntiLoop' (default -> Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink),
    # 'Iq2sAntiLoop' (IQ2S-AntiLoop-v3.zeink),
    # 'OraAntiLoop' / 'AntiLoop' (Ora-AntiLoop-v3.zeink), 'Ora' (Ora-2.6bpw.zeink),
    # 'Iq2s' (IQ2_S.zeink), or a custom file path.
    [string]$Model = 'Q2XlAntiLoop',

    # Shortcuts for -Model AntiLoop / -Model Ora.
    [switch]$AntiLoop,
    [switch]$Ora,

    [ValidateRange(1, 65535)]
    [int]$Port = 8080,

    [ValidateRange(1024, 493440)]
    [int]$Ctx = 190000,

    [ValidateRange(0, 16384)]
    [int]$VramCap = 0,

    [ValidateSet('Auto', 'Kv8', 'Kv6', 'Kv4', 'Kvq')]
    [string]$KvMode = 'Auto',

    [ValidateRange(0.0, 20.0)]
    [double]$ThinkScale = 0.0,

    [string]$HostAddr = '127.0.0.1',

    [ValidateRange(256, 493000)]
    [int]$Depth = 16384,

    # Screenshot compaction for vision tool loops: evict superseded screenshots
    # above -MaxImages down to -KeepImages (0 disables). High/low watermark keeps
    # the KV prefix stable across turns instead of sliding on every screenshot.
    [ValidateRange(0, 64)]
    [int]$MaxImages = 6,

    [ValidateRange(0, 64)]
    [int]$KeepImages = 2,

    [switch]$DenseKv,
    [switch]$NoDraft,
    [switch]$NoVision,
    [switch]$Rebuild,

    [string]$LogFile = '',

    [switch]$DryRun,
    [switch]$Help,

    # Extra arguments forwarded directly to zeink.exe (e.g. --decode, spec, --no-adaptive).
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'

# Level Zero / WDDM large-allocation unlock for Intel Arc B580 (Battlemage).
$env:NEOReadDebugKeys = '1'
$env:OverrideMaxMemAllocSize = '4294967295'
$env:ZE_FLAT_DEVICE_HIERARCHY = 'FLAT'

$repo = $PSScriptRoot
$exe = Join-Path $repo 'zig-out\bin\zeink.exe'

# Windows PowerShell turns native stderr into ErrorRecord objects when merged
# with 2>&1; unwrap them so no System.Management.Automation.RemoteException
# formatting ever leaks into the console or the debug log.
function Convert-NativeErrorRecord {
    process {
        if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { $_ }
    }
}

function Show-Help {
    @'
Start-Zeink.ps1 - Launcher for zeink (Inkling-2-Mini on Intel Arc B580)

Usage:
  .\Start-Zeink.ps1 [-Mode Serve|Debug|Turbo|Exact|Check|Bench|Pack] [-Model Q2XlAntiLoop|Iq2sAntiLoop|OraAntiLoop|AntiLoop|Ora|Iq2s|<path>] [-AntiLoop] [-Ora] [-MaxImages 6] [-KeepImages 2]
                    [-Port 8080] [-Ctx 190000 (340000 with Kvq)] [-VramCap 0 (auto, up to 8800 MiB)] [-KvMode Auto|Kv8|Kv6|Kv4|Kvq]
                    [-ThinkScale 0.0] [-DenseKv] [-NoDraft] [-NoVision] [-Rebuild] [-LogFile <path>]
                    [-DryRun] [extra args...]

Modes:
  Serve    100% Exact Intelligence OpenAI server (default): Top-8 + WHT-KV6 + FP32 glue + DFlash 2
  Debug    Serve with --debug verbose trace (sampling/effort/cache), teeing to logs\zeink-debug.log
  Turbo    Opt-in speed preset (--turbo): WS3P + L17-Coda 5.0, with WHT-KV6 by default
  Exact    Explicit alias for exact Serve mode
  Check    Run GPU qualification suite (all, or pass spec | prefix | needle | fidelity | vision)
  Bench    Run GPU profiler / decode benchmark (use -Depth 40960|65536|128000, or pass --decode)
  Pack     Pack a .gguf model into 64B-aligned .zeink (-Model <in.gguf> [out.zeink])

Examples:
  .\Start-Zeink.ps1                                   # Serve Q2_K_XL AntiLoop v3 (Exact + WHT-KV6) on :8080
  .\Start-Zeink.ps1 -Ora                              # Serve the base Ora-2.6bpw instead
  .\Start-Zeink.ps1 -Mode Debug -Rebuild              # Rebuild & trace to logs\zeink-debug.log
  .\Start-Zeink.ps1 -Mode Turbo                       # Serve with --turbo (WS3P + WHT-KV6 + Sparse)
  .\Start-Zeink.ps1 -Mode Check                       # Full GPU check (spec + prefix + needle)
  .\Start-Zeink.ps1 -Mode Bench -Depth 65536 --decode # 64K decode benchmark
  .\Start-Zeink.ps1 -Model Iq2s -NoVision             # Serve IQ2_S without vision projector
  .\Start-Zeink.ps1 -MaxImages 6 -KeepImages 2       # Watermark screenshot compaction (vision loops)
'@ | Write-Host
}

if ($Help) {
    Show-Help
    return
}

$modelDirs = @()
if ($env:ZEINK_MODELS_DIR) { $modelDirs += $env:ZEINK_MODELS_DIR }
$modelDirs += Join-Path $repo 'models'
$modelDirs += Split-Path -Parent $repo
if ($env:USERPROFILE) { $modelDirs += Join-Path $env:USERPROFILE 'llm' }

function Resolve-ModelFile {
    param(
        [string]$Spec,
        [string[]]$Dirs,
        [bool]$PreferPacked
    )

    if (-not $Spec) { return $null }

    if (Test-Path -LiteralPath $Spec -PathType Leaf) {
        return (Resolve-Path -LiteralPath $Spec).ProviderPath
    }

    $ext = [IO.Path]::GetExtension($Spec)
    if ($ext -ieq '.gguf' -or $ext -ieq '.zeink') {
        $base = [IO.Path]::GetFileNameWithoutExtension($Spec)
        $explicitDir = [IO.Path]::GetDirectoryName($Spec)
        if ($explicitDir -and -not [IO.Path]::IsPathRooted($explicitDir)) {
            $explicitDir = Join-Path $repo $explicitDir
        }
    } else {
        $base = $Spec
        $explicitDir = $null
    }

    $searchDirs = @()
    if ($explicitDir) { $searchDirs += $explicitDir }
    $searchDirs += $Dirs

    $exts = if ($PreferPacked) { @('.zeink', '.gguf') } else { @('.gguf') }
    foreach ($dir in $searchDirs) {
        if (-not (Test-Path -LiteralPath $dir -PathType Container)) { continue }
        foreach ($e in $exts) {
            $candidate = Join-Path $dir "$base$e"
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return (Resolve-Path -LiteralPath $candidate).ProviderPath
            }
        }
    }
    return $null
}

$preferPacked = ($Mode -ne 'Pack')
$modelPath = $null
$modelChoice = if ($AntiLoop) { 'AntiLoop' } elseif ($Ora) { 'Ora' } else { $Model }
if ($Mode -eq 'Pack' -and $ExtraArgs -and $ExtraArgs.Count -ge 1 -and -not $PSBoundParameters.ContainsKey('Model')) {
    $modelPath = Resolve-ModelFile -Spec $ExtraArgs[0] -Dirs $modelDirs -PreferPacked $false
} elseif ($modelChoice -ieq 'Q2XlAntiLoop') {
    if ($preferPacked) {
        $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink' -Dirs $modelDirs -PreferPacked $true
    } else {
        $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-GSQ-RCO-Q2_K_XL-AntiLoop-v3-F16-attn.gguf' -Dirs $modelDirs -PreferPacked $false
    }
    if (-not $modelPath) {
        foreach ($fallback in @('Inkling-2-Mini-IQ2S-AntiLoop-v3', 'Inkling-2-Mini-Ora-AntiLoop-v3', 'Inkling-2-Mini-Ora-2.6bpw', 'Inkling-2-Mini-GSQ-RCO-IQ2_S')) {
            $modelPath = Resolve-ModelFile -Spec $fallback -Dirs $modelDirs -PreferPacked $preferPacked
            if ($modelPath) { break }
        }
    }
} elseif ($modelChoice -ieq 'Iq2sAntiLoop') {
    $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-IQ2S-AntiLoop-v3' -Dirs $modelDirs -PreferPacked $preferPacked
    if (-not $modelPath) {
        $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-GSQ-RCO-IQ2_S' -Dirs $modelDirs -PreferPacked $preferPacked
    }
} elseif ($modelChoice -ieq 'OraAntiLoop' -or $modelChoice -ieq 'AntiLoop') {
    $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-Ora-AntiLoop-v3' -Dirs $modelDirs -PreferPacked $preferPacked
    if (-not $modelPath) {
        $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-Ora-2.6bpw' -Dirs $modelDirs -PreferPacked $preferPacked
    }
    if (-not $modelPath -and $preferPacked) {
        $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-GSQ-RCO-IQ2_S' -Dirs $modelDirs -PreferPacked $true
    }
} elseif ($modelChoice -ieq 'Ora') {
    $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-Ora-2.6bpw' -Dirs $modelDirs -PreferPacked $preferPacked
    if (-not $modelPath -and $preferPacked) {
        $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-GSQ-RCO-IQ2_S' -Dirs $modelDirs -PreferPacked $true
    }
} elseif ($modelChoice -ieq 'Iq2s') {
    $modelPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-GSQ-RCO-IQ2_S' -Dirs $modelDirs -PreferPacked $preferPacked
} else {
    $modelPath = Resolve-ModelFile -Spec $modelChoice -Dirs $modelDirs -PreferPacked $preferPacked
}

$modelFolder = if ($modelPath) { Split-Path -Parent $modelPath } else { $modelDirs[0] }
$auxDirs = @($modelFolder) + $modelDirs

$draftPath = $null
if (-not $NoDraft -and $Mode -ne 'Pack') {
    $draftPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf' -Dirs $auxDirs -PreferPacked $false
    if (-not $draftPath) {
        $draftPath = Resolve-ModelFile -Spec 'Inkling-2-Mini-DFlash2-Draft-Q6_K.gguf' -Dirs $auxDirs -PreferPacked $false
    }
}

$mmprojPath = $null
if (-not $NoVision -and ($Mode -in @('Serve', 'Debug', 'Turbo', 'Exact', 'Check'))) {
    $mmprojPath = Resolve-ModelFile -Spec 'mmproj-Inkling-2-Mini-BF16.gguf' -Dirs $auxDirs -PreferPacked $false
    if (-not $mmprojPath) {
        $mmprojPath = Resolve-ModelFile -Spec 'mmproj-Inkling-2-Mini-F16.gguf' -Dirs $auxDirs -PreferPacked $false
    }
    if (-not $mmprojPath) {
        $mmprojPath = Resolve-ModelFile -Spec 'mmproj-Inkling-2-Mini-Q8_0.gguf' -Dirs $auxDirs -PreferPacked $false
    }
}

# Build zeink subcommand and flags.
$zeinkArgs = @()
$extra = @(if ($ExtraArgs) { $ExtraArgs })
$effKv = if ($KvMode -ne 'Auto') { $KvMode } else { 'Kv6' }
if ($effKv -eq 'Kvq') {
    if (-not $PSBoundParameters.ContainsKey('Ctx')) { $Ctx = 340000 }
    if ($Ctx -gt 340000) { throw 'KVQ supports a maximum context of 340000 tokens.' }
}

switch ($Mode) {
    'Pack' {
        $zeinkArgs += 'pack'
        if ($PSBoundParameters.ContainsKey('Model')) {
            if ($modelPath) { $zeinkArgs += $modelPath }
            if ($extra.Count -gt 0) { $zeinkArgs += $extra }
        } else {
            if ($extra.Count -ge 1) {
                $zeinkArgs += $(if ($modelPath) { $modelPath } else { $extra[0] })
                if ($extra.Count -gt 1) { $zeinkArgs += $extra[1..($extra.Count - 1)] }
            } elseif ($modelPath) {
                $zeinkArgs += $modelPath
            }
        }
        if ($zeinkArgs.Count -eq 2 -and (Split-Path $zeinkArgs[1] -Leaf) -ieq 'Inkling-2-Mini-GSQ-RCO-Q2_K_XL-AntiLoop-v3-F16-attn.gguf') {
            $zeinkArgs += Join-Path (Split-Path $zeinkArgs[1] -Parent) 'Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink'
        }
    }
    'Check' {
        $zeinkArgs += 'check'
        if ($extra.Count -ge 1 -and ($extra[0] -in @('all', 'spec', 'prefix', 'needle', 'fidelity', 'vision'))) {
            $zeinkArgs += $extra[0]
            $extra = @(if ($extra.Count -gt 1) { $extra[1..($extra.Count - 1)] })
        } else {
            $zeinkArgs += 'all'
        }
        if ($modelPath) { $zeinkArgs += @('--model', $modelPath) }
        if ($VramCap -gt 0) { $zeinkArgs += @('--vram-cap', "$VramCap") }
        if ($KvMode -ne 'Auto') { $zeinkArgs += ('--' + $KvMode.ToLowerInvariant()) }
        if ($NoDraft -or -not $draftPath) { $zeinkArgs += @('--draft', 'none') } else { $zeinkArgs += @('--draft', $draftPath) }
        if ($NoVision -or -not $mmprojPath) { $zeinkArgs += @('--mmproj', 'none') } else { $zeinkArgs += @('--mmproj', $mmprojPath) }
        if ($extra.Count -gt 0) { $zeinkArgs += $extra }
    }
    'Bench' {
        $zeinkArgs += @('bench', '--depth', "$Depth")
        if ($modelPath) { $zeinkArgs += @('--model', $modelPath) }
        if ($VramCap -gt 0) { $zeinkArgs += @('--vram-cap', "$VramCap") }
        if ($KvMode -ne 'Auto') { $zeinkArgs += ('--' + $KvMode.ToLowerInvariant()) }
        if ($NoDraft -or -not $draftPath) { $zeinkArgs += @('--draft', 'none') } else { $zeinkArgs += @('--draft', $draftPath) }
        if ($extra.Count -gt 0) { $zeinkArgs += $extra }
    }
    default {
        # Serve | Debug | Turbo | Exact
        $zeinkArgs += @('serve', '--host', $HostAddr, '--port', "$Port", '--ctx', "$Ctx")
        if ($modelPath) { $zeinkArgs += @('--model', $modelPath) }
        if ($VramCap -gt 0) { $zeinkArgs += @('--vram-cap', "$VramCap") }
        if ($Mode -eq 'Turbo') {
            $zeinkArgs += '--turbo'
            if ($PSBoundParameters.ContainsKey('ThinkScale')) {
                $zeinkArgs += @('--think-scale', $ThinkScale.ToString([Globalization.CultureInfo]::InvariantCulture))
            }
        } else {
            if ($PSBoundParameters.ContainsKey('ThinkScale')) {
                $zeinkArgs += @('--think-scale', $ThinkScale.ToString([Globalization.CultureInfo]::InvariantCulture))
            }
        }
        if ($KvMode -ne 'Auto') { $zeinkArgs += ('--' + $KvMode.ToLowerInvariant()) }
        if ($Mode -eq 'Debug') { $zeinkArgs += '--debug' }
        if ($MaxImages -ne 6) { $zeinkArgs += @('--max-images', "$MaxImages") }
        if ($KeepImages -ne 2) { $zeinkArgs += @('--keep-images', "$KeepImages") }
        if ($NoDraft -or -not $draftPath) { $zeinkArgs += @('--draft', 'none') } else { $zeinkArgs += @('--draft', $draftPath) }
        if ($NoVision -or -not $mmprojPath) { $zeinkArgs += @('--mmproj', 'none') } else { $zeinkArgs += @('--mmproj', $mmprojPath) }
        if ($extra.Count -gt 0) { $zeinkArgs += $extra }
    }
}

if ($DenseKv -and $Mode -ne 'Pack') { $zeinkArgs += '--dense-kv' }

$resolvedLog = $null
if (-not [string]::IsNullOrWhiteSpace($LogFile)) {
    $resolvedLog = if ([IO.Path]::IsPathRooted($LogFile)) { $LogFile } else { Join-Path $repo $LogFile }
} elseif ($Mode -eq 'Debug') {
    $resolvedLog = Join-Path $repo 'logs\zeink-debug.log'
}

$preview = @($exe) + $zeinkArgs | ForEach-Object {
    if ("$_" -match '\s') { '"' + $_ + '"' } else { "$_" }
}
$commandLine = $preview -join ' '

$modelName = if ($modelPath) { [IO.Path]::GetFileName($modelPath) } else { 'NOT FOUND' }
$draftName = if ($Mode -eq 'Pack') { 'n/a' }
             elseif ($NoDraft) { 'disabled (-NoDraft)' }
             elseif ($draftPath) { [IO.Path]::GetFileName($draftPath) }
             else { 'not found (disabled)' }
$visionName = if ($Mode -notin @('Serve', 'Debug', 'Turbo', 'Exact', 'Check')) { 'n/a' }
              elseif ($NoVision) { 'disabled (-NoVision)' }
              elseif ($mmprojPath) { [IO.Path]::GetFileName($mmprojPath) }
              else { 'not found (disabled)' }

Write-Host ''
Write-Host "  ZEINK  |  Mode: $Mode  |  Intel Arc B580 (bmg_g21)" -ForegroundColor Cyan
Write-Host '  --------------------------------------------------------' -ForegroundColor DarkCyan
Write-Host "  Model     : $modelName"
Write-Host "  Draft     : $draftName"
Write-Host "  Vision    : $visionName"
Write-Host "  VRAM Cap  : $(if ($VramCap -eq 0) { 'auto (up to 8800 MiB)' } else { "$VramCap MiB" })"
if ($Mode -in @('Serve', 'Debug', 'Turbo', 'Exact')) {
    $thinkShown = if ($PSBoundParameters.ContainsKey('ThinkScale')) {
        $ThinkScale.ToString([Globalization.CultureInfo]::InvariantCulture)
    } elseif ($Mode -eq 'Turbo') {
        '5.0 (turbo)'
    } else {
        '0.0 (unsteered)'
    }
    Write-Host "  Endpoint  : http://${HostAddr}:${Port}/v1  (ctx=$Ctx, kv=$effKv, think=$thinkShown)"
} elseif ($Mode -eq 'Bench') {
    Write-Host "  Depth     : $Depth tokens (kv=$effKv)"
}
if ($resolvedLog) {
    Write-Host "  Log File  : $resolvedLog" -ForegroundColor Yellow
}
if ($Mode -eq 'Debug' -or $DryRun) {
    Write-Host "  Command   : $commandLine" -ForegroundColor DarkGray
}
Write-Host ''

if ($DryRun) {
    Write-Host '  Dry run - zeink.exe was not started.'
    return
}

if (-not $modelPath -and $Mode -ne 'Pack') {
    throw "No model found for '$Model'. Searched: $($modelDirs -join ', ')"
}

Push-Location -LiteralPath $repo
try {
    $needsBuild = $Rebuild -or -not (Test-Path -LiteralPath $exe -PathType Leaf)
    if ($needsBuild) {
        $ocloc = $env:OCLOC
        if (-not $ocloc) {
            $defaultOcloc = 'C:\Program Files (x86)\Intel\oneAPI\ocloc\2025.1\bin\ocloc.exe'
            if (Test-Path -LiteralPath $defaultOcloc -PathType Leaf) {
                $ocloc = $defaultOcloc
            } else {
                $ocloc = (Get-Command ocloc.exe -CommandType Application -ErrorAction SilentlyContinue).Source
            }
        }
        if (-not $ocloc) {
            throw 'Intel ocloc was not found. Set OCLOC to the full path of ocloc.exe.'
        }
        $zig = (Get-Command zig.exe -CommandType Application -ErrorAction SilentlyContinue).Source
        if (-not $zig) {
            $zig = Get-ChildItem -LiteralPath (Join-Path $repo '.toolchain') -Directory -Filter 'zig-*' -ErrorAction SilentlyContinue |
                ForEach-Object { Join-Path $_.FullName 'zig.exe' } |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
                Select-Object -First 1
        }
        if (-not $zig) {
            throw 'Zig was not found on PATH or under .toolchain\zig-*\zig.exe.'
        }
        Write-Host "  Building ReleaseFast with $ocloc" -ForegroundColor Yellow
        & $zig build -Doptimize=ReleaseFast "-Docloc=$ocloc"
        if ($LASTEXITCODE -ne 0) { throw "zig build failed with exit code $LASTEXITCODE." }
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Build succeeded but $exe is missing." }
        Write-Host ''
    }

    if ($resolvedLog) {
        $logDir = Split-Path -Parent $resolvedLog
        if ($logDir -and -not (Test-Path -LiteralPath $logDir -PathType Container)) {
            New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        }
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        if ($resolvedLog) {
            & $exe @zeinkArgs 2>&1 | Convert-NativeErrorRecord | Tee-Object -FilePath $resolvedLog
        } else {
            & $exe @zeinkArgs 2>&1 | Convert-NativeErrorRecord
        }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }

    if ($exitCode -eq -1073741510) { return } # Ctrl+C / console close
    if ($exitCode -ne 0) { throw "zeink.exe exited with code $exitCode." }
} finally {
    Pop-Location
}
