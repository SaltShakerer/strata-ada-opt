# Zenodo Integration & DOI Registration Checklist (`ada-opt-v2`)

This repository is pre-configured with valid [`.zenodo.json`](.zenodo.json) and [`CITATION.cff`](CITATION.cff) metadata so GitHub + Zenodo can mint a permanent, citable DOI automatically on your first tagged release.

## Steps to Publish & Mint DOI

1. **Create the GitHub repository** under your account (`SaltShakerer`), e.g. `inkling2-sm89-ada-opt` (public, empty — do not auto-generate README or LICENSE).
2. **Push the verified local Git repository** (`main` branch first):
   ```powershell
   cd "<path-to-staged-ada-opt-v2>"
   git remote add origin https://github.com/SaltShakerer/strata-ada-opt.git
   git push -u origin main
   ```
3. **Enable Zenodo GitHub integration (BEFORE creating the Release):**
   - Sign in at **https://zenodo.org** with your GitHub account.
   - Open `https://zenodo.org/account/settings/github/` and flip the toggle **ON** for `strata-ada-opt`.
4. **Publish Release `v2.0.0`:**
   - Push the verified annotated tag (`git push origin v2.0.0`) and create GitHub Release **`v2.0.0`** (`v2.0.0 — Ada SM89 Looped-MoE Optimization & Ablation Artifact`).
   - Zenodo automatically archives the tagged snapshot, parses `.zenodo.json`, and mints both a **version DOI** and a **concept DOI**.
5. **Record the DOI:**
   - Add the minted DOI to `CITATION.cff` (`doi: "10.5281/zenodo.<ID>"`) and cite it on your resume, CV, and academic applications.
