# Ada SM89 Optimized v2 Launch Profiles: Inkling-2-Mini-SQ-10
# Uses bin\strata-inkling-ada-v2.exe (git branch ada-opt-v2, Phases 1-4).
# Profiles:
#   -balanced : p=36, lossless Phase 2 champion (P1_WIN + LoopCD=0.15 + shared_prefix=1, 32K ctx, 77.5% heldout_v2, 728.9 tok/s sat)
#   -longctx  : p=36, Phase 3 champion (+ STRATA_ADA_LOOP_KV=last-full, 2x VRAM global KV [1408 tok], 32K ctx, 283.3 tok/s worker_fleet)
#   -fleet    : p=52, winning Phase 4 champion (+ SWA_SHARE_MASK=0x07e, LOOP_KV_LOCAL=64, last-full, kv_keep=1024, 32K ctx, 77.5% heldout_v2 / 87.7 vtpm, 821.4 tok/s sat)
param(
    [ValidateSet("balanced", "longctx", "fleet")]
    [string]$Profile = "fleet",
    [int]$Port = 8081,
    [string]$BindHost = "127.0.0.1",
    [int]$Parallel = 0,
    [int]$MaxContext = 32768,
    [int]$KvKeepMiB = 0,
    [ValidateSet("none", "low")]
    [string]$ReasoningEffort = "none",
    [switch]$TurboMax
)

$ErrorActionPreference = "Stop"
$StrataRoot = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { Join-Path $HOME "Documents\Strata" }

if ($Parallel -le 0) {
    $Parallel = switch ($Profile) {
        "balanced" { 36 }
        "longctx"  { 36 }
        "fleet"    { 52 }
    }
}

if ($KvKeepMiB -le 0) {
    $KvKeepMiB = switch ($Profile) {
        "balanced" { 1536 }
        "longctx"  { 1536 }
        "fleet"    { 1024 }
    }
}

$CudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
if (Test-Path $CudaBin) {
    $env:PATH = "$CudaBin;$env:PATH"
}

$Py     = "$StrataRoot\Runtime\components\control\0.1.72\python\python.exe"
$CtlDir = "$StrataRoot\Runtime\components\control\0.1.72"
$Exe    = "$StrataRoot\benchmarks\inkling2-fleet-campaign\bin\strata-inkling-ada-v2.exe"
$Model  = "$StrataRoot\Models\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata"
$TokDir = "$StrataRoot\Models\packs\inkling-2-mini-sq-15\tokenizer"

$engineArgs = @(
    "--native", $Model,
    "--max-context", "$MaxContext",
    "--parallel", "$Parallel",
    "--kv", "k8v4",
    "--kv-offload", "on",
    "--draft", "off",
    "--vram-experts-gb", "10",
    "--vram-reserve-mib", "256"
)
if ($TurboMax) { $engineArgs += "--turbo-max" }

$libDirs = @()
if (Test-Path $CudaBin) { $libDirs += $CudaBin }

$cfgPath = Join-Path $env:TEMP "strata-inkling-sq10-ada-v2-$Profile-p$Parallel-$Port.json"
$cfg = @{
    exe              = $Exe
    args             = $engineArgs
    cwd              = $CtlDir
    tokenizer        = $TokDir
    model_name       = "inkling-2-mini-sq10-ada-v2-$Profile-p$Parallel"
    arch             = "inkling2_loop"
    log              = "$StrataRoot\benchmarks\inkling2-fleet-campaign\logs\live-sq10-ada-v2-$Profile-p$Parallel-$Port.engine.log"
    lib_dirs         = $libDirs
    port             = $Port
    host             = $BindHost
    parallel         = $Parallel
    drafting         = "off"
    gpu              = 0
    gpus_asked       = $true
    vision           = $false
    reasoning_effort = $ReasoningEffort
}
$cfg | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $cfgPath

# Clear profile-specific vars if inherited from parent environment
Remove-Item Env:STRATA_ADA_LOOP_KV -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_ADA_LOOP_KV_LOCAL -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_ADA_SWA_SHARE_MASK -ErrorAction SilentlyContinue

# Base Ada SM89 v2 configuration (P1_WIN + LoopCD=0.15 + shared_prefix=1)
$env:STRATA_ADA_HOST_EMBED     = "1"
$env:STRATA_ADA_SLAB           = "1"
$env:STRATA_ADA_KV_VRAM_CTX    = "auto"
$env:STRATA_ADA_KV_KEEP_MIB    = "$KvKeepMiB"
$env:STRATA_ADA_Q8_TC          = "1"
$env:STRATA_ADA_MX8_V2         = "1"
$env:STRATA_ADA_UNEMBED_Q8     = "1"
$env:STRATA_ADA_PACK_QKV       = "1"
$env:STRATA_ADA_SK_TC_MIN      = "96"
$env:STRATA_ADA_SK_DP4A_M      = "8"
$env:STRATA_ADA_TIGHT_RESERVE  = "1"
$env:STRATA_ADA_DENSE_OPT      = "1"
$env:STRATA_ADA_SHARED_PREFIX  = "1"
$env:STRATA_INKLING_SHARED_PREFIX = "1"
$env:STRATA_ADA_LOOP_CD_OMEGA  = "0.15"
$env:STRATA_INKLING_EFFORT     = $ReasoningEffort
$env:STRATA_PAR_COUNTERS       = "1"

switch ($Profile) {
    "balanced" {
        # Phase 2 lossless champion: full per-pass KV
    }
    "longctx" {
        # Phase 3 champion: 2x VRAM global KV via last-full sharing
        $env:STRATA_ADA_LOOP_KV       = "last-full"
        $env:STRATA_ADA_LOOP_KV_LOCAL = "0"
    }
    "fleet" {
        # Phase 4 champion: p=52 + last-full + local=64 + progressive 6-layer SWA sharing (0x07e)
        $env:STRATA_ADA_LOOP_KV        = "last-full"
        $env:STRATA_ADA_LOOP_KV_LOCAL  = "64"
        $env:STRATA_ADA_SWA_SHARE_MASK = "0x07e"
    }
}

Write-Host "[ada-v2] Launching profile=$Profile parallel=$Parallel max_context=$MaxContext kv_keep_mib=$KvKeepMiB effort=$ReasoningEffort on http://${BindHost}:${Port}/v1"

Push-Location $CtlDir
try {
    & $Py -m serve.server --engine strata --config $cfgPath --host $BindHost --port $Port --no-api-key
} finally {
    Pop-Location
}
