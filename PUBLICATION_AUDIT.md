# Final Pre-Publication Audit — `ada-opt-v2` (Pre-Release `main`)

**Audited:** `2026-12-04`  
**Author:** Lorenzo Inocencio (`SaltShakerer`)  
**Release Type:** Archived Research & Engineering Artifact (No ongoing support commitment)

| Audit Dimension | Verdict | Verified Evidence |
|---|---|---|
| **1. Git History** | **PASS** | Clean 3-commit linear history on `main`, authored exclusively under `Lorenzo Inocencio <337815342+SaltShakerer@users.noreply.github.com>`, no version tags pushed yet (versioning & Zenodo release deferred). No checkpoint refs, build clutter, or temporary artifacts. |
| **2. Attribution & Origins** | **PASS** | Explicitly classifies this release as a **Substantial Modification / Extension** of `Niko1221/Strata@03bb4f4`. Credits `iamwavecut/ninfer-all` (LoopCD-Hidden reference), `Niko1221/Strata#7675` (ported, benchmarked, and rejected zero-ULP kernels), Lorenzo's architectural/experimental/hardware leadership, and multi-agent AI implementation stack in `ATTRIBUTION.md`. |
| **3. Licensing** | **PASS** | Verified upstream `Niko1221/Strata@03bb4f4` uses the **MIT License** (`Copyright (c) 2026 Niko1221 and the Strata contributors`). `LICENSE` preserves the upstream MIT notice alongside `Copyright (c) 2026 Lorenzo Inocencio`. No model weights or proprietary binaries are redistributed. |
| **4. Benchmark Defensibility** | **PASS** | `verify_report.py` passes **`24/24`** deterministic checks directly against the archived raw JSONs (`benchmarks/raw/` & `benchmarks/v2_logs/phase4/`). Separates hardware OC gains (`+12.9%` micro, `560.08 GB/s` GDDR6) from software gains; preserves all **5 rejected ablations** with root-cause microarchitectural explanations and exact scope (RTX 4090 Laptop `sm_89`, 16 GiB, `SQ-10`). |
| **5. Privacy & Security** | **PASS** | Automated secret/PII/Tier-X scan across all files: **`0` secret leaks, `0` private transcripts, `0` uncensored launchers/configs, `0` Tier-X mentions**. All 10 launcher/script files parameterized via `STRATA_ROOT` / `VS2022_ROOT` (`0` hardcoded user paths in code/docs; raw JSONs retained unmodified for evidentiary integrity, containing only generic `PC` Windows paths). |
| **6. Reproducibility & Zenodo** | **PASS** | Both `strata_ada_sm89_opt.patch` (`125,182 B`) and `strata_ada_sm89_opt_v2.patch` (`209,811 B`) verified **byte-for-byte identical** (`exact_match=True`) to `git diff 03bb4f4..ada-opt` and `03bb4f4..ada-opt-v2`. All PowerShell launchers (`ParseErrors=0`) and Python harnesses (`py_compile` OK) syntax-verified. Valid `.zenodo.json`, `CITATION.cff`, and `ZENODO_RELEASE_CHECKLIST.md` included. |
