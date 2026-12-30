# FGF21 alcohol Mendelian randomisation analysis code

Analysis code for the study *Fibroblast growth factor 21 alcohol associations reflect distal metabolic loci rather than proximal protein regulation: a Mendelian randomisation study*.

## Repository contents and offline reproduction archive

This public repository contains the complete analysis source code, the numerical reference baselines, the dependency list, the FinnGen R13 distal trans external-replication extracts (`inputs_r13_trans_ext/`), and the input manifests and provenance records (`inputs/*.json`, `inputs/Zhou_00README.txt`, `inputs/gscan_trans10_tableS3_aligned.tsv`).

For end-to-end execution without network access or external database accounts, the accompanying Supporting Information archive (`FGF21_Addiction_offline_code.zip`) additionally bundles the larger regional summary-statistic extracts under `inputs/`, the 1000 Genomes EUR LD reference subset (`inputs/ld_ref/`), the GRCh38-to-GRCh37 liftOver chain file (`inputs/chain/`), and the published supplementary workbook (`inputs/jhep_mmc4_official_supplementary.xlsx`, originating from the cited publication's public supplementary materials and bundled solely to facilitate peer review). Large third-party input extracts and the publisher-owned workbook are not redistributed as separate files in this Git repository.

Only publicly available, de-identified summary statistics and public reference panels are used. No individual-level genotype or proteomic data are distributed. Every file tracked in this repository is listed with its SHA-256 digest in `CHECKSUMS.txt`.

## Source files

- `run_all.py`: end-to-end pipeline entry point. Runs the mathematical checks and input SHA-256 verification, cis and distal-trans Mendelian randomisation (MR), colocalisation, conditional analyses, multi-method MR, single-instrument Wald ratios, FinnGen R13 external replication, and writes the 21 result tables (`*.tsv`) to the output directory.
- `analysis_lib.py`, `validate_math.py`: shared statistical helpers and mathematical verification gates (instrument standard errors, LD matrix checks, delta-method and finite-difference cross-checks, and Monte Carlo propagation checks).
- `rev2_external_analysis.py`: FinnGen R13 distal trans replication, extended metabolic and liver endpoints, LD-decoupling and colocalisation summaries.
- `mr_tsmr_core.R`: multi-method MR through `TwoSampleMR::mr`. Point estimates, standard errors and P values are taken directly from `TwoSampleMR`. Confidence intervals use quantiles matched to each estimator's P-value distribution: normal quantiles for IVW, weighted median and Wald ratios; Student t quantiles with `k - 2` and `k - 1` degrees of freedom for MR-Egger and weighted/simple mode. A built-in check verifies that CI-based P values and `TwoSampleMR` P values agree.
- `coloc_abf_core.R`: `coloc::coloc.abf` colocalisation and prior sensitivity (`p12 = 10^-6, 5x10^-6, 10^-5, 10^-4`).
- `expected_results.json`, `rev2_expected_results.json`: reference output digests used by `--verify` (row counts, numeric column means, and key MR estimates).
- `inputs_r13_trans_ext/`: FinnGen R13 distal trans locus extracts and manifest (`manifest_r13_trans_ext.json`).

## Requirements

- Python 3.10 or later; packages listed in `requirements.txt` (`numpy`, `pandas` < 3.0, `scipy`, `openpyxl`, `pyliftover`).
- R (verified on R 4.6.2) with packages `TwoSampleMR` (0.7.14), `coloc` (5.2.3) and `data.table` (1.18.6.1) installed.
  Install in R with `install.packages(c("TwoSampleMR", "coloc", "data.table"))` (or `remotes::install_github("MRCIEU/TwoSampleMR")` for `TwoSampleMR`).

## Running the analysis

In the unpacked offline reproduction archive (`FGF21_Addiction_offline_code.zip`, which contains the complete `inputs/` directory), run from the root directory:

```bash
pip install -r requirements.txt
python run_all.py --out results
```

If `Rscript` is not on `PATH`, set `RSCRIPT_BIN` to the full path of the `Rscript` executable; if R packages are installed in a non-default library, set `R_LIBS_USER` or `R_EXTRA_LIB` to that library path. The pipeline reads inputs from `inputs/` and `inputs_r13_trans_ext/` relative to `run_all.py` and writes all result tables to `--out`. When running from a clone of this Git repository alone, place the remaining large input extracts from the Supporting Information archive into `inputs/` at the same relative paths before running.

## Verifying against the reference baseline

```bash
python run_all.py --out results_verify --verify expected_results.json
```

With `--verify`, the pipeline checks row counts, numeric column means (relative tolerance `1e-8`) and key MR effect estimates (absolute tolerance `1e-10`) for every result table and for the FinnGen R13 summaries, then writes `verification_report.json` and prints `VERIFICATION PASSED`. Repository file integrity can also be checked with `sha256sum -c CHECKSUMS.txt` (or by verifying the hashes in `inputs/input_manifest.json`).

## Table mapping

The pipeline writes intermediate and result tables to `--out`. Supplementary Tables S1–S21 in the manuscript map to these outputs as follows:

- Table S1 (`S1_DataSources_Overlap`): compiled from the public data-source metadata and `inputs/` manifests.
- Tables S2–S16: read directly from the root result TSVs in `--out`, in order: `focal_instrument_ld_and_presence.tsv` (S2), `official_channel_mr_python.tsv` (S3), `twosamplemr_all_methods.tsv` (S4), `twosamplemr_heterogeneity.tsv` (S5), `twosamplemr_egger_intercept.tsv` (S6), `steiger_directionality.tsv` (S7), `official_trans_per_snp_and_loo.tsv` (S8), `cis_channel_mr_python.tsv` (S9), `cis_LDblock_gls_ivw.tsv` (S10), `cis_focal_wald_proteinup.tsv` (S11), `channel_contrast_tests.tsv` (S12), `coloc_abf_summary.tsv` (S13), `conditional_gls_focal.tsv` (S14), `official_mediation_decomposition.tsv` (S15) and `official_mvmr_fgf21_estimates.tsv` (S16). Full-window colocalisation posteriors are also written to `coloc_abf_posterior_main.tsv`, and instrument–exposure–outcome pairing records to `mr_instrument_exposure_outcome_pairs.tsv`.
- Table S17 (`S17_Reproducibility_QC`): assembled from `run_metadata_and_math_gate.json` (software versions, sample-size parameters, input SHA-256 digests) and `inputs_r13_trans_ext/manifest_r13_trans_ext.json`.
- Tables S18–S21: read from `--out/rev2_external/`, namely `r13_rev2_trans_mr_summary.tsv` (S18), `r13_rev2_trans_per_snp.tsv` (S19), `r13_rev2_cis_focal_marginal.tsv` (S20) and `r13_rev2_cis_conditional_gls.tsv` (S21).

Main-text Tables 2 and 3 and Figures 1–4 and S1–S3 are derived from these same result tables. In `mr_tsmr_core.R` and `run_all.py` (multiplicative random-effects IVW via `phi = max(1, Q/(k - 1))`), intervals use `phi`-scaled standard errors on the normal scale, matching Table 2 and Table S18 conventions.
