> **Archived & Consolidated into AdaStack (`SaltShakerer/adabackend`)**
>
> This repository has been superseded by the canonical **AdaStack** repository:
> **[https://github.com/SaltShakerer/adabackend](https://github.com/SaltShakerer/adabackend)**
>
> All contents, raw benchmark evidence, patches, and verification scripts from this campaign are preserved under:
> [`research/campaigns/inkling2-ada-opt/`](https://github.com/SaltShakerer/adabackend/tree/master/research/campaigns/inkling2-ada-opt)
>
> This repository remains archived in read-only form to preserve its original commit history and citations.

---
# Inkling-2-Mini Ada (`sm_89`) CUDA Optimization Campaign (`ada-opt` & `ada-opt-v2`)

> **Release Status:** **Archived Research & Engineering Artifact** — Published as-is for technical reference, reproducibility, and academic/portfolio citation. This is not an actively supported consumer product and carries no ongoing support or maintenance commitments.  
> **Classification:** Substantial Modification / Extension of Upstream Software ([`Niko1221/Strata@03bb4f4`](https://github.com/Niko1221/Strata/commit/03bb4f4), MIT) + Original Evaluation & Hardware Telemetry Suite  
> **Research Program:** Companion repository to [`SaltShakerer/strata-ada-opt-qwen4`](https://github.com/SaltShakerer/strata-ada-opt-qwen4) (Qwen4-35B-A3B `sm_89` optimization record, verified MTP patch, and ablation study anchored to `Niko1221/Strata@119f81f`) — part of the same broader Strata Ada (`sm_89`) inference optimization research program (standalone Git histories).  
> **Author:** Lorenzo Inocencio (`SaltShakerer`)  
> **Hardware Platform:** NVIDIA GeForce RTX 4090 Laptop GPU (`sm_89`, 76 SMs, 64 MiB L2, 16 GiB GDDR6 256-bit, 175 W TDP)

---

## Overview

This repository packages reproducible CUDA/C++ patches, raw HTTP and micro-benchmark JSON datasets, hardware telemetry CSVs, a 10-layer core sliding-window-attention (`SWA`) KLD sensitivity study, and explicitly documented negative ablations for **Inkling-2-Mini** (26.4B looped Mixture-of-Experts, `SQ-10.strata`, `k8v4` KV cache, `3072/3072` VRAM-resident experts) on a 16 GiB Ada Lovelace (`sm_89`) laptop GPU.

All engine modifications are anchored byte-for-byte against upstream commit **`Niko1221/Strata@03bb4f4`** (`2026-12-02 08:17:15 +0100`):
- **`patches/strata_ada_sm89_opt.patch`** (`ada-opt`, commit `b6b5008`, `125,182 B`): `6` CUDA files changed (`+1,460 / -130` lines)
- **`patches/strata_ada_sm89_opt_v2.patch`** (`ada-opt-v2`, commit `78cdae9`, `209,811 B`): `8` C++/CUDA files changed (`+2,220 / -248` lines)

## Headline Verified Results (`Inkling-2-Mini-SQ-10.strata`, `k8v4`, `3072/3072` VRAM Experts)

| Configuration | Slots / Ctx | Micro (`512/64`) | HTTP Sat (`tok/s`) | `worker_fleet_lean` (`acc` / `vtpm`) | `worker_fleet` 2.4K (`acc` / `vtpm` / `tps` / `cache`) | Unseen `heldout_v2` 40-task (`acc` / `vtpm`) |
|---|---|---:|---:|---|---|---|
| Stock `Strata 0.1.72` (stock clk) | `p=36` / `32K` | `503.1` | `439.8` | `81.2%` / `56.1` | — | — |
| `ada-opt` (stock clk) | `p=36` / `32K` | `709.6` | `682.3` | `71.9%` / `66.5` | `84.4%` / `19.8` / `136.8` / `0.0%` | — |
| Phase 0 OC Control (`ada-opt` + `10004 MHz` mem) | `p=36` / `32K` | `801.3` | `723.1` | `78.1%` / `82.6` | `84.4%` / `20.2` / `142.8` / `0.0%` | `75.0%` / `88.2` |
| Phase 1 (`keepalive+15ms` + cross-slot `shared_prefix=1`) | `p=36` / `32K` | `801.3` | `723.0` | `78.1%` / `79.4` | `78.1%` / `34.0` / `251.0` / `81.7%` | `77.5%` / `91.7` |
| Phase 2 (`+ LoopCD-Hidden ω=0.15, ref=first`) | `p=36` / `32K` | `801.3` | `728.9` | `84.4%` / `89.8` | `81.2%` / `35.6` / `253.5` / `81.7%` | `77.5%` / `91.0` |
| Phase 3 (`+ last-full` global KV, `loc=64`, `longctx`) | `p=48` / `32K` | `853.4` (`p=44`) | `771.7` | `78.1%` / `76.0` | `84.4%` / `33.3` / `225.8` / `81.7%` | **`80.0%`** / `85.1` |
| **Phase 4 Champ (`0x07e` 6-layer SWA + `loc=64`, `fleet`)** | **`p=52` / `32K`** | `891.4` (`0x07f`) | **`821.4`** | `81.2%` / `80.0` | `71.9%` / **`44.0`** / `346.4` / `81.7%` | **`77.5%`** / `87.7` |
| Phase 4 2.4K-Peak (`0x07f`, `2816` VRAM KV) | `p=48` / `32K` | `878.9` | `805.3` | `78.1%` / `74.8` | `78.1%` / **`49.5`** / **`390.7`** / `81.7%` | `75.0%` / `83.8` |
| Phase 4 Ceiling (`0x07f`, rejected by quality gate) | `p=64` / `32K` | **`932.3`** (`966.6` `448/128`) | **`847.8`** | `78.1%` / `72.0` | `71.9%` / `32.5` / `266.4` / `81.7%` | `65.0%` (rejected) |

## Quick Verification & Reproduction

1. **Verify all reported numbers directly against the raw JSON dataset (no GPU required):**
   ```bash
   python verify_report.py
   ```
2. **Apply the patch to upstream `Niko1221/Strata@03bb4f4`:**
   ```bash
   git clone https://github.com/Niko1221/Strata.git
   cd Strata && git checkout 03bb4f4
   git apply /path/to/patches/strata_ada_sm89_opt_v2.patch
   ```
3. **Environment variables for portable launchers/scripts:** Set `STRATA_ROOT` to your local Strata directory (defaults to `~/Documents/Strata`) and `VS2022_ROOT` to your MSVC 2022 installation before running `benchmarks/cuda/build_ink.bat` or `launch/*.ps1`.

## Companion Repository

- **[`SaltShakerer/strata-ada-opt-qwen4`](https://github.com/SaltShakerer/strata-ada-opt-qwen4)** — Companion Ada (`sm_89`) optimization study for **Qwen4-35B-A3B** anchored to `Niko1221/Strata@119f81f` (`v0.2.26`), including the verified MTP drafter residency patch (`0001-eta-mtp-drop-trunk-copies.patch`), quality/perplexity gates, long-context/fleet scaling, and negative-results catalogue. Both repositories are standalone artifacts in the same broader Strata Ada optimization research program.

## Documentation & Governance
- [REPORT.md](REPORT.md) — Full microarchitectural methodology, hardware telemetry (`560.08 GB/s` sustained GDDR6 read at `P0 / 10004 MHz`), 10-layer core SWA `--kld-eval` sensitivity discovery (`L14–L16` vs. `0x07e`), and all explicitly rejected ablations.
- [ATTRIBUTION.md](ATTRIBUTION.md) — Strict separation of upstream code, ported references, human architectural leadership, and AI-assisted implementation.
- [PUBLICATION_AUDIT.md](PUBLICATION_AUDIT.md) — Pre-publication audit across Git history, attribution, MIT licensing, benchmark defensibility, privacy, and reproducibility.
- [CITATION.cff](CITATION.cff) & [.zenodo.json](.zenodo.json) — Machine-readable citation and Zenodo DOI registration metadata.
- [LICENSE](LICENSE) — MIT License preserving upstream `Niko1221/Strata` copyright.
