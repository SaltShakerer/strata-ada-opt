# Ada SM89 Optimized Launch Profile: Inkling-2-Mini-Ora-2.6bpw
# Defaults to -Parallel 36 (full 32K context/slot, 1664 VRAM global KV tokens, 3072/3072 VRAM experts).
param(
    [int]$Port = 8081,
    [string]$BindHost = "127.0.0.1",
    [int]$Parallel = 36,
    [int]$MaxContext = 32768
)

$CudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
if (Test-Path $CudaBin) {
    $env:PATH = "$CudaBin;$env:PATH"
}

$Py     = "$StrataRoot\Runtime\components\control\0.1.72\python\python.exe"
$CtlDir = "$StrataRoot\Runtime\components\control\0.1.72"
$Exe    = "$StrataRoot\benchmarks\inkling2-fleet-campaign\bin\strata-inkling-ada.exe"
$Model  = "$StrataRoot\Models\inkling-2-mini-bench\Inkling-2-Mini-Ora-2.6bpw.gguf"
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

$libDirs = @()
if (Test-Path $CudaBin) { $libDirs += $CudaBin }

$cfgPath = Join-Path $env:TEMP "strata-inkling-ora26-ada-opt-p$Parallel-$Port.json"
$cfg = @{
    exe        = $Exe
    args       = $engineArgs
    cwd        = $CtlDir
    tokenizer  = $TokDir
    model_name = "inkling-2-mini-ora26-ada-p$Parallel"
    arch       = "inkling2_loop"
    log        = "$StrataRoot\benchmarks\inkling2-fleet-campaign\logs\live-ora26-ada-p$Parallel-$Port.engine.log"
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

# Clear SQ-10-only flags if inherited from parent environment
Remove-Item Env:STRATA_ADA_MX8_V2 -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_ADA_SK_TC_MIN -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_ADA_SK_DP4A_M -ErrorAction SilentlyContinue

# Verified Ada SM89 ORA_WIN configuration
$env:STRATA_ADA_HOST_EMBED    = "1"
$env:STRATA_ADA_SLAB          = "1"
$env:STRATA_ADA_KV_VRAM_CTX   = "auto"
$env:STRATA_ADA_Q8_TC         = "1"
$env:STRATA_ADA_UNEMBED_Q8    = "1"
$env:STRATA_ADA_PACK_QKV      = "1"
$env:STRATA_ADA_DENSE_OPT     = "1"
$env:STRATA_ADA_TIGHT_RESERVE = "1"
$env:STRATA_INKLING_EFFORT    = "none"
$env:STRATA_PAR_COUNTERS      = "1"

Push-Location $CtlDir
try {
    & $Py -m serve.server --engine strata --config $cfgPath --host $BindHost --port $Port --no-api-key
} finally {
    Pop-Location
}
