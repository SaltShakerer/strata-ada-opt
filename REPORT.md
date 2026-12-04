# Technical Report: Ada (`sm_89`) CUDA Inference Optimizations for Inkling-2-Mini

**Author:** Lorenzo Inocencio (`SaltShakerer`)  
**Upstream Base:** `Niko1221/Strata@03bb4f4` (`strata-inkling 0.1.72`)  
**Hardware:** NVIDIA GeForce RTX 4090 Laptop GPU (`sm_89`, 76 SMs, 64 MiB L2, 16 GiB GDDR6, 175 W TDP)  
**Target Model:** `Inkling-2-Mini-SQ-10.strata` (26.4B looped MoE, 24 layers × 48 visits, 128 experts top-8, `k8v4` KV cache, `3072/3072` VRAM-resident experts)

---

## 1. Hardware Telemetry & Experimental Controls (Phase 0)

Before testing any software modifications, we built a standalone `sm_89` CUDA bandwidth kernel (`benchmarks/cuda/vram_bw_test.cu`) using `>128 MiB` working sets to bypass the 64 MiB L2 cache and sampled live `nvidia-smi` telemetry under load:
- **Clocks & Power State:** Sustained **`P0`** (`10004 MHz` GDDR6, no CUDA P2 clamp), `1965–2610 MHz` core, `171.2–174.8 W`, `59–64 °C`.
- **Sustained Raw GDDR6 Read Bandwidth:** `544.68 GB/s` (256 MiB), `552.26 GB/s` (512 MiB), **`560.08 GB/s`** sustained 4.0 s read (`87.5%` of `640.26 GB/s` theoretical, `+21.7%` vs. stock `~460 GB/s`), `502.35 GB/s` device copy.
- **ECC / Numerical Integrity Gate:** `--batch-check 16 --parallel 36` on the immutable control binary (`strata-inkling-ada.exe`) matched stock clocks bit-for-bit (`mean KL 0.027992`, `max KL 0.095529`, `0` flips with solo gap `> 0.5`).
- **Zero-WDDM-Spill Discipline:** Windows DWM/desktop processes held `1.94–2.44 GiB` VRAM during the campaign. Setting `STRATA_ADA_KV_KEEP_MIB=1536` (control/Phases 1–3) and `1024–1280` (Phase 4) kept every promoted benchmark free of PCIe Shared-GPU-Memory paging (`164–175 W` sustained).
- **Anti-Overfitting Gate (`heldout_v2`):** Alongside the 32-task `worker_fleet` / `worker_fleet_lean` suites, `benchmarks/scripts/bench_suite_v2.py` adds **40 completely unseen, execution-validated tasks** (14 Python, 10 3D math, 10 Roblox Luau, 6 strict JSON). No configuration could be promoted as default if it regressed `heldout_v2`.

---

## 2. Iterative Engineering Progression (Phases 1–4)

### Phase 1 — Transport, Cross-Slot Prefix Cloning & Zero-ULP CUDA Ablations
- **HTTP Keep-Alive + 15 ms Prefill Stagger:** Outperformed `urllib/0ms`, `sse/0ms`, and `keepalive/30ms` (`730.6 tok/s` sat, `86.4 vtpm` lean). **Promoted.**
- **Cross-Slot Shared Prefix (`STRATA_ADA_SHARED_PREFIX=1`):** Unlocked `shared_prefix=1` past Strata's `p <= 8` cap via GPU-to-GPU global KV copying + a single 66 MiB shared SWA/ShortConv checkpoint across all `36–64` slots. On the 2.4K-system-prompt `worker_fleet`, cache reuse jumped **`0% → 81.7%`** (`65,536/80,226` tokens), cutting median prompt latency **`4.26×`** (`4,962 → 1,165 ms`), wall time **`-45.0%`**, and raising `worker_fleet` `vtpm` **`+68.4%`** (`20.2 → 34.0`). **Promoted.**

### Phase 2 — RMS-Matched `LoopCD-Hidden` & Reasoning Effort Tuning
- Ported RMS-matched `LoopCD-Hidden` (`iamwavecut/ninfer-all`) into `ink_kernels.cuh` / `ink_runner.cuh` (`STRATA_ADA_LOOP_CD_OMEGA`, `STRATA_ADA_LOOP_CD_REF=first|prev`), applying contrastive scaling to both the final core state and core residual block.
- Swept `omega ∈ {0.15, 0.20, 0.25, 0.30}` and `ref ∈ {first, prev}`. **`omega=0.15, ref=first`** lifted `worker_fleet_lean` (`78.1% → 84.4%`, `89.8 vtpm`), cut runaway thinking (`9 → 6`), held `heldout_v2` at `77.5%`, and stacked synergistically with Phase 3 (`+9.4 pp` on `worker_fleet_lean` vs. `last-full` without LoopCD). **Promoted.**

### Phase 3 — Shared-Loop Global KV (`last-full`) & Optional Local Ring
- Implemented `kv_owner[48]` aliasing (`STRATA_ADA_LOOP_KV=last-full`, reducing `8 → 4` global KV caches) + optional per-pass local ring (`STRATA_ADA_LOOP_KV_LOCAL=<N>`).
- Halved host KV RAM (`14.1 → 6.9 GiB`, `-51.1%`), doubled in-VRAM global KV (`704 → 1,408` tok/slot at `p=36`), eliminated the 2048-token PCIe cliff (`435.8 → 549.0 tok/s`, **`+26.0%`**), and restored full **`32K` context at `p=44..48`** (`p=48, loc=64` hit **`80.0%` = 32/40** on `heldout_v2` and `771.7 tok/s` HTTP sat). **Promoted.**

### Phase 4 — 10-Layer Core SWA Sensitivity Discovery & Selective Sharing (`STRATA_ADA_SWA_SHARE_MASK`)
- Rather than applying uniform `last-all` (`0x3ff`), we added a 10-bit layer mask (`STRATA_ADA_SWA_SHARE_MASK`) over the 10 core SWA layers (`{6, 7, 8, 9, 10, 12, 13, 14, 15, 16}`, saving `167.5 MiB/layer` at `p=52`, `206 MiB/layer` at `p=64`) and ran an exhaustive single-layer `--kld-eval` sweep (`benchmarks/v2_logs/phase4/phase4_sweep_results.json`):
  - **7 low-sensitivity early/mid core layers** (`dNLL -0.034..+0.096`, `Top-1 >= 87.9%`): `L13` (`0x040`, KLD `0.213`), `L10` (`0x010`, `0.223`), `L7` (`0x002`, `0.233`), `L9` (`0x008`, `0.292`), `L8` (`0x004`, `0.305`), `L12` (`0x020`, `0.356`), `L6` (`0x001`, `0.399`).
  - **3 high-sensitivity late core layers** driving `last-all` collapse: `L15` (`dNLL +0.346`), `L14` (`+0.352`), `L16` (`+0.588`, PPL `27.61`, Top-1 `75.8%`).
- Cumulative `--kld-eval` (`step1_cum_kld.json`) confirmed `0x07f` (`KLD 0.609, PPL 21.50`) outperformed `last-full` alone (`0x000`, `0.703 / 21.75`) and dramatically beat `last-all` (`0x3ff`, `0.943`, Top-1 `68.0%`).
- **Quality-gated champion (`fleet`):** `p=52`, `32K` ctx, `0x07e` (6 safest layers, excluding `L6` + `L14–L16`, saving `1.01 GiB` VRAM), `local=64`, `LoopCD=0.15`, `shared_prefix=1` → **`821.4 tok/s`** HTTP saturated, **`44.0 vtpm` (`346.4 tok/s`)** on 2.4K-prefix `worker_fleet` (`2.18×` OC control), **`77.5%` (`31/40`)** on unseen `heldout_v2`. At `p=48` (`0x07f`, `2816` VRAM KV), `worker_fleet` peaked at **`49.5 vtpm` / `390.7 tok/s`** (`2.45×` OC control).

---

## 3. Explicitly Rejected Ablations (Negative Findings)

Every negative experiment is preserved in `benchmarks/raw/` and gated OFF by default:
1. **`STRATA_ADA_L2_EVICT=1` (`L2::evict_first` + `L1::no_allocate`, ported from `Strata#7675`):** Passed `--batch-check 16` (`0` flips > `0.5`), but regressed `p=36` micro-bench decode **`800.1 → 708.4 tok/s` (`-91.7 tok/s`)**. Root cause: at `p=36`, active experts serve `10–20` tokens across `off_m += 8` loops where 64 MiB L2/L1 reuse accelerates multi-token `dp4a<8>`, unlike low-batch (`M=1..4`) speculative verification.
2. **`STRATA_ADA_FUSED_SPLITK=1` (fused Split-K GQA, ported from `Strata#7675`):** Passed parity, but regressed `p=36` decode **`800.1 → 788.3 / 791.2 tok/s`** (`sp=2/4`). Root cause: `M=36 × 8 KV heads = 288 CTAs` already saturates all 76 SMs in single-pass GQA; Split-K adds partial DRAM writes and atomic retirement overhead.
3. **`LoopCD-Hidden` `omega >= 0.20` and `ref=prev`:** Trailed `omega=0.15 (ref=first)` on `heldout_v2`.
4. **`reasoning_effort=low|medium|tiered` as fleet default:** `low` hit **`93.8%`** on `worker_fleet_lean` and **`80.0%`** on `heldout_v2`, but `>2×` longer completions halved throughput (`48.9 / 48.0 vtpm`). Exposed as opt-in `-ReasoningEffort low`.
5. **`0x07f` at `p=52/56/64` as default:** Reached **`966.6 tok/s`** micro-bench (`448/128`) and **`847.8 tok/s`** HTTP saturated at `p=64`, but dropped unseen `heldout_v2` to `65.0–72.5%` — caught and rejected by the `heldout_v2` gate in favor of `0x07e` (`p=52`).
