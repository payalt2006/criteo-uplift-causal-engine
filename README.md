# criteo-uplift-causal-engine

Reproducible uplift-modeling pipeline on the Criteo Uplift Prediction Dataset v2.1 (13,979,592 rows). It ranks users by estimated incremental effect (S/T/X-learners, `CausalForestDML`) rather than by propensity to convert. The models sit inside an experimentation harness with randomization checks, paired bootstrap comparisons, CUPED variance reduction, DoWhy refutations and a budgeted targeting simulation.

## Key Results

Qini coefficient, 3-fold out-of-fold on all 13,979,592 rows, 95% Poisson-bootstrap CIs. "Diff vs Propensity" is the paired bootstrap difference ([results/paired_comparisons.json](results/paired_comparisons.json)).

| Model | Visit Qini [95% CI] | Visit diff vs Propensity [95% CI] | Conversion Qini [95% CI] | Conversion diff vs Propensity [95% CI] |
| :--- | :--- | :--- | :--- | :--- |
| Propensity (non-causal baseline) | 0.0848 [0.0822, 0.0878] | n/a | 0.1892 [0.1747, 0.2029] | n/a |
| S-learner | 0.0895 [0.0866, 0.0923] | +0.00477 [+0.00330, +0.00635] | 0.1825 [0.1693, 0.1960] | -0.00670 [-0.01070, -0.00317] |
| T-learner | 0.0839 [0.0809, 0.0868] | -0.00089 [-0.00402, +0.00203] | 0.1280 [0.1159, 0.1390] | -0.06121 [-0.07312, -0.05095] |
| X-learner | 0.0892 [0.0865, 0.0920] | +0.00446 [+0.00179, +0.00696] | 0.1570 [0.1428, 0.1714] | -0.03227 [-0.04157, -0.02330] |

These CIs reflect evaluation-sample noise only (OOF scores held fixed), not model-training variance across refits.

- **Validity:** SRM check passes (p = 0.9989, though it is weakly informative since Criteo's true assignment ratio is unpublished); all 12 features have |SMD| <= 0.0488; propensity AUC is 0.5097 [0.5086, 0.5108]. The control-only baseline check found a small arm imbalance: treated users have +0.00261 [+0.00239, +0.00278] higher predicted baseline visit probability (0.04083 vs 0.03822).
- **Visit:** S- and X-learners beat Propensity; the T-learner is indistinguishable from it.
- **Conversion (negative result for causal learners):** on this sparse outcome (0.2917% base rate), Propensity beats every causal learner, and all three paired differences are negative with CIs excluding 0.
- **Variance reduction:** GBDT-CUPED cuts A/B estimator variance by 28.05% (n = 50,000) and 31.33% (n = 200,000). Monte Carlo noise is about +/-3.6-3.9 pp, so gaps of a few points between CUPED variants are within noise. A/A false positive rates are 3.5%-5.5% at alpha = 0.05.
- **Adjusted ATE:** 0.00644-0.00808 across adjustment methods, versus the raw difference of 0.010342. All three DoWhy refuters pass.
- **Policy simulation (assumed $50.00/conversion, $0.05/contact; illustrative, not observed in Criteo):** S/X CATE learners win on incremental visits (10% budget: S-learner 87,226.2 vs Propensity 71,537.1). Propensity wins on assumed net value and incremental conversions at every selective budget (<100%), e.g. at 20% budget on visit scores, $556,683.03 and 13,929.6 conversions (86.5% of the full-population 16,102.7).

Full tables and methodology: [REPORT.md](REPORT.md). Design decisions and worked metric examples: [docs/DESIGN_NOTES.md](docs/DESIGN_NOTES.md).

## Pipeline Architecture

```mermaid
flowchart LR
    A["01_prepare_data.py<br/>Download & Polars Streaming Parquet"] --> B["02_validity_checks.py<br/>SRM, SMD Balance, Propensity AUC"]
    A --> I["09_control_only_baseline_check.py<br/>Control-Only Baseline Shift"]
    A --> C["03_train_evaluate.py<br/>3-Fold OOF: Random, Propensity, S/T/X"]
    A --> D["04_causal_forest.py<br/>2M/2M Holdout CausalForestDML"]
    A --> E["05_cuped_study.py<br/>200-Rep A/A & A/B Variance Study"]
    A --> F["06_dowhy_refutation.py<br/>Backdoor Identification & Refuters"]
    C --> J["10_paired_comparisons.py<br/>Paired Poisson(1) Qini Diffs"]
    C --> G["07_policy_simulation.py<br/>Budget Frontier & ROI Sensitivity"]
    B & C & D & E & F & G --> H["08_make_figures.py<br/>Publication PNGs (150 DPI)"]
```

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/). All thread pools are capped at 8 threads in [configs/default.yaml](configs/default.yaml).

```bash
make setup data checks baseline-check train paired-comparisons forest cuped dowhy policy figures
```

Or run the full pipeline in one command:

```bash
make all
```

Every script supports `--help` and `--sample-frac` (for fast smoke runs before full-data execution).

## Hardware & Runtime

Measured on a Windows 11 laptop (Intel64 16-logical-CPU processor, 23.71 GB RAM) with `compute.max_threads: 8`:

| Pipeline Step | Script | Scope | Observed Runtime | Output Artifact |
| :--- | :--- | :--- | :--- | :--- |
| Train & Evaluate (`visit`) | [scripts/03_train_evaluate.py](scripts/03_train_evaluate.py) | 13,979,592 rows, 3-fold OOF, 200 boot | 1,215.89 s (20.26 min) | [results/model_comparison_visit.json](results/model_comparison_visit.json) |
| Train & Evaluate (`conversion`) | [scripts/03_train_evaluate.py](scripts/03_train_evaluate.py) | 13,979,592 rows, 3-fold OOF, 200 boot | 1,943.01 s (32.38 min) | [results/model_comparison_conversion.json](results/model_comparison_conversion.json) |
| Paired Comparisons | [scripts/10_paired_comparisons.py](scripts/10_paired_comparisons.py) | 13,979,592 OOF rows x 2 outcomes, 200 boot | 241.86 s (4.03 min) | [results/paired_comparisons.json](results/paired_comparisons.json) |
| Control-Only Baseline Check | [scripts/09_control_only_baseline_check.py](scripts/09_control_only_baseline_check.py) | 1.05M ctrl train / 12.93M eval, 200 boot | 112.53 s (1.88 min) | [results/control_only_baseline.json](results/control_only_baseline.json) |
| Causal Forest DML | [scripts/04_causal_forest.py](scripts/04_causal_forest.py) | 2M train / 2M holdout (`visit`) | 511.38 s (8.52 min) | [results/causal_forest_visit.json](results/causal_forest_visit.json) |
| CUPED / CUPAC Study | [scripts/05_cuped_study.py](scripts/05_cuped_study.py) | 2.8M pre-fit + 200 reps x 2 sizes | 87.44 s (1.46 min) | [results/cuped_study.json](results/cuped_study.json) |
| DoWhy Refutation | [scripts/06_dowhy_refutation.py](scripts/06_dowhy_refutation.py) | 1M stratified sample, 30 sims/refuter | 116.03 s (1.93 min) | [results/dowhy_refutation.json](results/dowhy_refutation.json) |
| Policy Simulation | [scripts/07_policy_simulation.py](scripts/07_policy_simulation.py) | 13,979,592 OOF rows x 2 sources | 28.32 s (0.47 min) | [results/policy_simulation.json](results/policy_simulation.json) |

*(Ingestion (`01_prepare_data.py`), validity checks (`02_validity_checks.py`), and figure generation (`08_make_figures.py`) do not record `total_runtime_s` in their JSON outputs; `08_make_figures.py` completes in seconds from JSON summaries.)*

## Repository Structure

```text
criteo-uplift-causal-engine/
├── .github/workflows/ci.yml      # Ruff + pytest CI on synthetic data (no dataset download)
├── configs/default.yaml          # Paths, seeds, model hyperparameters, 8-thread cap
├── docs/DESIGN_NOTES.md          # Engineering & statistical design notes + metric worked examples
├── reports/figures/              # Committed 150-DPI PNG visualizations
├── results/                      # Committed JSON metrics, run log, and NUMBERS_AUDIT.md
├── scripts/                      # Thin CLI entry points (01 through 10, all support --help)
├── src/uplift/                   # Core package (data, checks, models, evaluation, cuped, causal, policy, plots)
├── tests/                        # Synthetic-data unit & regression tests (zero data/ dependency)
├── Makefile                      # Reproducible pipeline targets
├── REPORT.md                     # Technical report with full tables, math, and caveats
└── pyproject.toml                # uv / PEP 621 project metadata
```

## Testing & Code Quality

All unit tests run on fast synthetic data with planted treatment effects and strict post-treatment (`exposure`) leakage guards—no dataset files in `data/` are required.

```bash
uv run ruff check .
uv run pytest -q
```

## Dataset Citation & License

- Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling*. Proceedings of the AdKDD & TargetAd Workshop, KDD 2018.
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., et al. (2021). *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling* (Criteo Uplift Prediction Dataset v2.1). arXiv:2111.10106.

**Licensing:** Repository source code is released under the **MIT License** — see [LICENSE](LICENSE) (Payal Tatawat). The **Criteo Uplift Prediction Dataset (`criteo/criteo-uplift`)** is governed by its own **CC-BY-NC-SA-4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International) license on Hugging Face and is not redistributed in this repository.
