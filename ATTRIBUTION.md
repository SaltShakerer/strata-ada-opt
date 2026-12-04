# Attribution & Provenance — `ada-opt` / `ada-opt-v2`

## Project Classification
**Substantial Modification / Extension of Upstream Software** + **Original Evaluation & Telemetry Suite**.

## 1. Upstream & Third-Party Foundations (Not Authored by Lorenzo Inocencio)
- **Strata Inference Engine (`Niko1221/Strata`, commit `03bb4f4`, `2026-12-02`):** Base C++/CUDA Inkling-2-Mini inference engine (`~1.45M` LOC upstream repo; `strata-inkling` 0.1.72, `serve.server` control plane, `k8v4` KV format, and existing `sm_89`/`sm_120` kernel infrastructure).
- **LoopCD-Hidden Algorithm (`iamwavecut/ninfer-all`):** Reference RMS-matched hidden-state contrastive decoding formulation ported into Strata's CUDA runner behind `STRATA_ADA_LOOP_CD_OMEGA` / `STRATA_ADA_LOOP_CD_REF` and empirically evaluated across `omega ∈ {0.15, 0.20, 0.25, 0.30}` and `ref ∈ {first, prev}`.
- **Zero-ULP CUDA Candidates (`Niko1221/Strata#7675`):** `L2::evict_first` + `L1::no_allocate` and fused Split-K merge+gating ported behind `STRATA_ADA_L2_EVICT` and `STRATA_ADA_FUSED_SPLITK`, benchmarked at `p=36` on `sm_89`, found to regress throughput (`-91.7 tok/s` and `-8.9..-11.8 tok/s`), and gated OFF by default.
- **Model Weights:** `Inkling-2-Mini-SQ-10.strata` (Thinking Machines Lab / Strata). No model weights are distributed in this package.

## 2. Original Modifications & Engineering Artifacts (`+2,220 / -248` LOC across 8 engine files + harnesses)
- **Modified Engine Files (`03bb4f4..78cdae9`):**
  - `engine/src/inkling2/cuda/ink_attn.cuh`
  - `engine/src/inkling2/cuda/ink_cuda_backend.cu`
  - `engine/src/inkling2/cuda/ink_kernels.cuh`
  - `engine/src/inkling2/cuda/ink_moe_cuda.cuh`
  - `engine/src/inkling2/cuda/ink_rtx5090_fp8.cuh`
  - `engine/src/inkling2/cuda/ink_runner.cuh`
  - `engine/src/inkling2/ink_backend.h`
  - `engine/src/inkling2/ink_serve.h`
- **Original Additions & Scientific Contributions:**
  - `sm_89` Ada memory-hierarchy & compute optimizations (`STRATA_ADA_HOST_EMBED`, `STRATA_ADA_SLAB`, `STRATA_ADA_Q8_TC`, `STRATA_ADA_MX8_V2`, `STRATA_ADA_UNEMBED_Q8`, `STRATA_ADA_PACK_QKV`, `STRATA_ADA_DENSE_OPT`).
  - Cross-slot GPU-to-GPU shared prefix cloning unlocked past `p <= 8` (`STRATA_ADA_SHARED_PREFIX=1`) with 66 MiB SWA/ShortConv checkpoint sharing (`0% → 81.7%` cache hit rate at `p=36..64`).
  - Shared-loop global KV aliasing (`STRATA_ADA_LOOP_KV=last-full`) + optional per-pass local ring (`STRATA_ADA_LOOP_KV_LOCAL`), halving host KV RAM (`-51.1%`) and restoring `32K` context at `p=44..64`.
  - **10-Layer Core SWA Sensitivity Discovery & Bitmask Implementation (`STRATA_ADA_SWA_SHARE_MASK`):** Empirically localized `last-all` (`0x3ff`) quality collapse to the 3 late core SWA layers (`L14–L16`), deriving the `0x07e` 6-layer mask that reclaims `1.01 GiB` VRAM at `p=52` while preserving `77.5%` unseen `heldout_v2` accuracy.
  - Original CUDA bandwidth verifier (`benchmarks/cuda/vram_bw_test.cu`), 40-task unseen execution-validated benchmark suite (`benchmarks/scripts/bench_suite_v2.py`), and reproducible PowerShell launch profiles (`launch/`).

## 3. Human Leadership vs. AI-Assisted Implementation
- **Lorenzo Inocencio (Author / Lead Architect & Experimentalist):** Defined performance targets, hardware OC configuration & live P0/ECC verification, experimental control methodology (immutable `strata-inkling-ada.exe` control binary, zero-WDDM-spill VRAM floor, `--batch-check 16` numerical parity gate, unseen 40-task `heldout_v2` anti-overfitting gate), ablation promotion/rejection criteria, and multi-agent orchestration workflow.
- **AI Coding & Review Agents Used:** Executed under T3 Code orchestration (`gemini-4-neon` lead orchestrator; delegated CUDA implementation/benchmarking workers; independent verification passes). Complete timestamped decision transcripts are archived privately in the author's provenance vault.
