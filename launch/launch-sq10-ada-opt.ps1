# Ada SM89 Optimized Launch Profile: Inkling-2-Mini-SQ-10
# Defaults to -Parallel 36 (full 32K context/slot, 3328 VRAM global KV tokens, 3072/3072 VRAM experts).
# Pass -PeakThroughput (or -Parallel 48) for peak saturated throughput (722.7 tok/s vs 682.3 tok/s at p=36).
param(
    [int]$Port = 8081,
    [string]$BindHost = "127.0.0.1",
    [int]$Parallel = 36,
    [int]$MaxContext = 32768,
    [switch]$PeakThroughput,
    [switch]$TurboMax
)

if ($PeakThroughput -and -not $PSBoundParameters.ContainsKey("Parallel")) {
    $Parallel = 48
}
if ($Parallel -ge 44 -and -not $PSBoundParameters.ContainsKey("MaxContext")) {
    $MaxContext = 16384
}

$CudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
if (Test-Path $CudaBin) {
    $env:PATH = "$CudaBin;$env:PATH"
}

$Py     = "$StrataRoot\Runtime\components\control\0.1.72\python\python.exe"
$CtlDir = "$StrataRoot\Runtime\components\control\0.1.72"
$Exe    = "$StrataRoot\benchmarks\inkling2-fleet-campaign\bin\strata-inkling-ada.exe"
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

$cfgPath = Join-Path $env:TEMP "strata-inkling-sq10-ada-opt-p$Parallel-$Port.json"
$cfg = @{
    exe        = $Exe
    args       = $engineArgs
    cwd        = $CtlDir
    tokenizer  = $TokDir
    model_name = "inkling-2-mini-sq10-ada-p$Parallel"
    arch       = "inkling2_loop"
    log        = "$StrataRoot\benchmarks\inkling2-fleet-campaign\logs\live-sq10-ada-p$Parallel-$Port.engine.log"
    lib_dirs   = $libDirs
    port       = $Port
    host       = $BindHost
    parallel   = $Parallel
    drafting   = "off"
    gpu        = 0
    gpus_asked = $true
    vision     = $false
}
$cfg | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $cfgPath

# Verified Ada SM89 P3_WIN configuration
$env:STRATA_ADA_HOST_EMBED    = "1"
$env:STRATA_ADA_SLAB          = "1"
$env:STRATA_ADA_KV_VRAM_CTX   = "auto"
$env:STRATA_ADA_Q8_TC         = "1"
$env:STRATA_ADA_MX8_V2        = "1"
$env:STRATA_ADA_UNEMBED_Q8    = "1"
$env:STRATA_ADA_PACK_QKV      = "1"
$env:STRATA_ADA_SK_TC_MIN     = "96"
$env:STRATA_ADA_SK_DP4A_M     = "8"
$env:STRATA_ADA_TIGHT_RESERVE = "1"
$env:STRATA_ADA_DENSE_OPT     = "1"
$env:STRATA_INKLING_EFFORT    = "none"
$env:STRATA_PAR_COUNTERS      = "1"

Push-Location $CtlDir
try {
    & $Py -m serve.server --engine strata --config $cfgPath --host $BindHost --port $Port --no-api-key
} finally {
    Pop-Location
}
