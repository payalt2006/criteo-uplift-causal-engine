# Technical Report: Causal Uplift Modeling & Experimentation Toolkit on Criteo Uplift v2.1

**Author:** Payal Tatawat  
**Dataset:** Criteo Uplift Prediction Dataset v2.1 (`13,979,592` rows)  
**Environment:** Python 3.12, `uv`, fixed 8-thread compute cap, deterministic seed (`42`)

---

## 1. Executive Summary & Honest Headlines

This project builds a reproducible causal uplift modeling and experimentation harness on the full **13.98M-row Criteo Uplift v2.1** dataset. Rather than optimizing a single leaderboard score in isolation, the pipeline verifies experiment randomization integrity, benchmarks causal meta-learners and Causal Forests against propensity and random baselines with paired bootstrap comparisons, measures pre-treatment covariate variance reduction via CUPED/CUPAC, runs DoWhy causal identification and refutation checks, and translates model rankings into budget-constrained targeting frontiers.

Three headline findings emerge directly from the experimental artifacts:

1. **CATE learners (`S`/`X`) win on `visit` Qini and incremental visits, while `Propensity` wins on sparse `conversion` Qini and assumed conversion net value:** On full-data 3-fold out-of-fold (OOF) evaluation for the primary outcome `visit` (`4.6992%` overall rate), **S-learner** (`Qini = 0.089538`, `uplift@10% = 0.062395`) and **X-learner** (`Qini = 0.089231`) outperform the non-causal **Propensity** baseline (`Qini = 0.084771`, `uplift@10% = 0.051173`) in paired Poisson(1) bootstrap comparisons (`S - Propensity = +0.004767`, 95% CI `[+0.003300, +0.006353]`, `share > 0 = 1.000`; `X - Propensity = +0.004460`, `[+0.001790, +0.006956]`, `share > 0 = 0.995`). However, on the sparse secondary outcome `conversion` (`0.2917%` overall rate), **Propensity** (`Qini = 0.189225`) outperforms every causal learner in paired comparisons (`S - Propensity = -0.006697`, `[-0.010700, -0.003173]`, `share > 0 = 0.000`).
2. **A small pre-treatment imbalance shifts covariate-adjusted ATEs below the unadjusted arm difference:** While Sample Ratio Mismatch (`p = 0.9989` against `0.85`, though nearly uninformative because Criteo's true assignment probability is unpublished) and per-feature marginal Standardized Mean Differences (`max |SMD| = 0.0488 < 0.10`) pass standard thresholds, 5-fold LightGBM propensity ROC-AUC on 2M rows is `0.50966` (`95% CI [0.50857, 0.51075]`), and a reproducible control-only LightGBM baseline model (`results/control_only_baseline.json`) predicts `+0.002613` (`95% CI [+0.002393, +0.002779]`) higher baseline visit probability in the treated arm (`0.040829` vs `0.038215`). Across covariate-adjusted estimators using `f0..f11`, the adjusted ATE is model-dependent in the range `0.00644–0.00808` (`0.0023–0.0039` below the raw difference-in-means `0.010342`).
3. **GBDT-CUPED cuts variance by ~28–31% with null-calibrated Type-I error, and Propensity leads conversion-value targeting while CATE learners lead visit targeting:** Pre-fitted GBDT-CUPED achieves `28.05%` (`n = 50,000`) and `31.33%` (`n = 200,000`) empirical variance reduction (subject to `~10.03%` relative MC SE on variance estimates, `~3.6–3.9` pp paired SE on variance-reduction %), with A/A false positive rates (`0.035–0.040`) consistent with calibration under the null. Under illustrative *assumed* scenario economics (`$50.00`/conversion, `$0.05`/contact—not observed in Criteo), **CATE learners win on incremental visits** (`visit`-scored 10% budget: S-learner `87,226.2` vs Propensity `71,537.1`), whereas **Propensity achieves the highest assumed net value and incremental conversions at every selective budget (`<100%`) for both score sources** (`$556,683.03` / `86.5%` capture at 20% budget for `visit`-scored Propensity vs `$528,229.19` / `83.0%` for S-learner).

---

## 2. Problem Framing

Suppose a marketing team can contact only a fraction $b \in (0, 1]$ of users at contact cost $c > 0$ per targeted user, and each incremental conversion yields value $v > 0$. Under Rubin's potential-outcomes framework with binary treatment $T_i \in \{0, 1\}$, covariates $X_i \in \mathbb{R}^{12}$, and binary outcome $Y_i \in \{0, 1\}$, the Conditional Average Treatment Effect (CATE) is:

$$\tau(x) = \mathbb{E}[Y_i(1) - Y_i(0) \mid X_i = x] = \mu_1(x) - \mu_0(x)$$

where $\mu_t(x) = \mathbb{P}(Y_i = 1 \mid X_i = x, T_i = t)$ under ignorability $(Y(0), Y(1)) \perp T \mid X$, positivity $0 < \mathbb{P}(T=1 \mid X=x) < 1$, and SUTVA.

Ranking users by outcome propensity $\mathbb{P}(Y=1 \mid X=x)$ can conflate *sure things* ($\mu_0(x)$ high, $\tau(x) \approx 0$) with *persuadables* ($\tau(x) > 0$). Under a fixed contact budget $b$, optimal expected incremental net value ranks users in descending order of true $\tau_{\text{conv}}(x)$ (until $\tau_{\text{conv}}(x) < c / v$ or the budget binds)—though in finite samples under severe sparsity or covariate imbalance, lower-variance propensity rankings can outperform noisy CATE difference estimators. In parallel, an experimentation platform evaluating such policies requires randomization diagnostics (SRM, balance, multivariate propensity AUC), variance reduction (CUPED/Lin/CUPAC), and sensitivity/refutation checks when covariate imbalance exists.

---

## 3. Data & Experiment Validity Checks

### 3.1 Dataset Summary & Leakage Guard

Using streaming Polars (`scripts/01_prepare_data.py`), the `297.0 MiB` gzipped CSV (`311,422,618` bytes) was converted to a `113.55 MiB` zstd-compressed Parquet file (`119,065,949` bytes) with `Float32` features (`f0..f11`) and `Int8` binary flags (`treatment`, `conversion`, `visit`, `exposure`).

| Metric | Overall | Control ($T=0$) | Treatment ($T=1$) | Unadjusted Arm Diff | Source |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Row Count | `13,979,592` | `2,096,937` (`15.0000%`) | `11,882,655` (`85.0000%`) | — | `data_summary.json` |
| `visit` Rate | `0.046992` (`656,929` visits) | `0.038201` | `0.048543` | `+0.010342` (`+1.0342 pp`) | `data_summary.json`, `model_comparison_visit.json` |
| `conversion` Rate | `0.002917` (`40,774` convs) | `0.001938` | `0.003089` | `+0.001152` (`+0.1152 pp`) | `data_summary.json`, `model_comparison_conversion.json` |
| `exposure` Rate | `0.030631` | `0.000000` | `0.036037` | `+0.036037` (post-treatment) | `data_summary.json` |

**Post-treatment leakage guard:** `exposure` records whether a treated user actually saw an ad (`0.0` in control, `3.6037%` in treatment) and is strictly post-treatment. `validate_feature_columns()` in `src/uplift/data.py` raises `ValueError` if `exposure` appears in any feature list across model training, covariate checks, CUPED, or DoWhy.

**Data-quality invariants (`results/validity_checks.json`):**
- `total_nulls = 0` across all 16 columns and `13,979,592` rows.
- `constant_columns = []`.
- Structural invariant `visit == 0 => conversion == 0`: `0` violations (`passed = true`).
- Exact duplicate check on a deterministic sample of `1,000,000` rows: `11,583` duplicate rows (`duplicate_rate = 0.011583`, i.e., `1.1583%`). While several features are low-cardinality (`f1` has `60` unique values, `f5` has `132`, `f11` has `136`), others are high-cardinality (`f0` has `2,181,959` unique values, `f2` has `808,663`, `f7` has `622,143`, `f10` has `483,634`), so exact duplicates cannot be explained solely by feature discretisation; without user identifiers, repeated ad-log impressions or default/bucketed records cannot be separated from distinct users sharing identical covariate vectors.

### 3.2 SRM, Covariate Balance (SMD), Propensity AUC, and Control-Only Baseline Check

| Check | Result | Threshold / Reference | Status / Interpretation | Source |
| :--- | :--- | :--- | :--- | :--- |
| Sample Ratio Mismatch (SRM) | Observed `0.85000013` vs `0.85`, $\chi^2 = 1.82 \times 10^{-6}$, $p = 0.9989$ | $\alpha = 0.001$ | Pass (`srm_detected = false`), but **nearly uninformative**: Criteo's true assignment probability is unpublished and `0.85` is inferred from the sample | `validity_checks.json` |
| Standardized Mean Diff (SMD) | $\max \|\text{SMD}\| = 0.048836$ (`f3`: `-0.0488`, `f6`: `-0.0404`, `f5`: `-0.0306`) | $\|\text{SMD}\| \le 0.10$ | All 12 means below `0.10` (`flagged_features = []`), but SMD misses variance differences (e.g., `f1` variance ratio `s_t^2 / s_c^2 = 1.32`) | `validity_checks.json` |
| 5-Fold Propensity ROC-AUC | `0.50966` (`95% CI [0.50857, 0.51075]`) on `2,000,000` rows | `0.5000` (pure random) | Statistically above `0.50` -> small pre-treatment imbalance | `validity_checks.json` |
| Control-Only Baseline Check | Treated pred `0.040829` vs Control pred `0.038215`; diff `+0.002613` `[+0.002393, +0.002779]` | `0.0000` (no baseline shift) | Residualized diff `+0.007620` `[+0.007334, +0.007919]` vs raw `+0.010233` `[+0.009845, +0.010594]` | `control_only_baseline.json` |

![Pre-Treatment Covariate Balance Love Plot](reports/figures/covariate_balance_love_plot.png)

**Reproducible Control-Only Baseline Check (`scripts/09_control_only_baseline_check.py`):** To test whether the small propensity signal (`AUC = 0.50966`), `f3`/`f6` mean shifts, and higher-moment differences like `f1`'s `~1.32` variance ratio are predictive of outcome rates, a fixed-parameter LightGBM `visit` classifier was fit exclusively on a random `50%` of control rows (`1,048,468` rows) and evaluated on all remaining unseen rows (`1,048,469` held-out control rows + `11,882,655` treated rows = `12,931,124` rows, `results/control_only_baseline.json`). Mean predicted baseline visit probability was **`0.040829`** (`0.04083`) in the treated arm vs **`0.038215`** (`0.03822`) in the held-out control arm—a **`+0.002613`** baseline shift (`95%` evaluation-sample bootstrap CI `[+0.002393, +0.002779]`). Subtracting per-row predicted baselines (`y - p`) from the unseen-set raw difference (`+0.010233`, CI `[+0.009845, +0.010594]`) yields a residualized visit difference of **`+0.007620`** (`95% CI [+0.007334, +0.007919]`). Thus, the 12 covariates carry a small but outcome-predictive pre-treatment imbalance between arms, which explains why covariate-adjusted estimators in Sections 7–8 (`0.00644–0.00808`) sit `0.0023–0.0039` below the unadjusted full-data difference-in-means (`0.010342`).

---

## 4. Methods

All tree-based baselines and meta-learners share the identical fixed LightGBM configuration (`n_estimators=300`, `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=1000`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `n_jobs=8`, `random_state=42`) with no hyperparameter sweep so comparisons isolate estimator structure:

- **Random (`RandomScorer`):** Assigns uniform random scores in $[0, 1]$ as an uninformative baseline (expected Qini/AUUC $\approx 0$).
- **Propensity (`PropensityScorer`):** Fits a single `LGBMClassifier` predicting $\hat{p}(x) = \mathbb{P}(Y=1 \mid X=x)$ ignoring treatment; ranks users by baseline outcome likelihood ("target likely responders").
- **S-Learner (`SLearner`):** Fits a single `LGBMClassifier` $\hat{\mu}(x, t)$ with treatment appended as a feature, then predicts $\hat{\tau}_S(x) = \hat{\mu}(x, 1) - \hat{\mu}(x, 0)$; regularizes treatment heterogeneity via shared tree splits.
- **T-Learner (`TLearner`):** Fits two separate classifiers—$\hat{\mu}_1(x)$ on treated rows and $\hat{\mu}_0(x)$ on control rows—and predicts $\hat{\tau}_T(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$; avoids cross-arm pooling, which increases estimation variance on the smaller `15%` control arm.
- **X-Learner (`XLearner`, Künzel et al., 2019):** Addresses the `85/15` arm imbalance in two stages:
  1. Fit Stage-1 arm outcome models $\hat{\mu}_1(x)$ (treated) and $\hat{\mu}_0(x)$ (control), then construct cross-arm imputed treatment effects:
     $$D_i^1 = Y_i^1 - \hat{\mu}_0(X_i^1) \quad (\text{for } T_i=1), \qquad D_i^0 = \hat{\mu}_1(X_i^0) - Y_i^0 \quad (\text{for } T_i=0)$$
  2. Fit Stage-2 LightGBM regressors $\hat{\tau}_1(x)$ on $(X^1, D^1)$ and $\hat{\tau}_0(x)$ on $(X^0, D^0)$, and combine via design propensity weighting:
     $$\hat{\tau}_X(x) = g(x)\hat{\tau}_0(x) + \bigl(1 - g(x)\bigr)\hat{\tau}_1(x)$$
     Because `SMD < 0.1` on all features (with propensity AUC `0.5097` indicating only a small imbalance) and Stage-1 models $\hat{\mu}_1, \hat{\mu}_0$ already condition on $X$, we set $g(x) = \hat{e} \approx 0.85$ as the constant design propensity. This gives `85%` weight to $\hat{\tau}_0(x)$—which leverages the `11.88M`-row treated model $\hat{\mu}_1$ to impute control counterfactuals—without injecting propensity-model variance into Stage-2 weights.
- **CausalForestDML (`CausalForestModel`, EconML / Wager & Athey, 2018; Chernozhukov et al., 2018):** Uses Double Machine Learning (Robinson orthogonalization) with 2-fold cross-fitted LightGBM nuisances $\hat{m}(x) = \mathbb{E}[Y \mid X=x]$ and $\hat{e}(x) = \mathbb{P}(T=1 \mid X=x)$:
  $$Y_i - \hat{m}(X_i) = \tau(X_i)\bigl(T_i - \hat{e}(X_i)\bigr) + \varepsilon_i$$
  An honest forest (`n_estimators=200`, `min_samples_leaf=500`, `max_samples=0.45`, `subforest_size=4`) estimates $\hat{\tau}(x)$ from residual-on-residual splits and provides Bootstrap-of-Little-Bags (BLB) standard errors for ATE inference.

---

## 5. Evaluation Protocol

- **Full-Data Stratified OOF CV (`scripts/03_train_evaluate.py`):** 3-fold `StratifiedKFold` stratified jointly on `2 * treatment + outcome` across all `13,979,592` rows. Every user receives a strictly out-of-fold score before evaluation.
- **Causal Forest Holdout (`scripts/04_causal_forest.py`):** Because fitting `CausalForestDML` on 14M rows is memory- and compute-prohibitive on a 24 GB laptop, `CausalForestDML` and all 5 comparison models are trained on a stratified `2,000,000`-row slice and evaluated on a disjoint stratified `2,000,000`-row holdout slice.
- **Metrics (`src/uplift/evaluation.py`):**
  - **Qini curve:** $Q(\phi) = Y_t(\phi) - Y_c(\phi)\frac{N_t(\phi)}{N_c(\phi)}$ over 101 quantile points $\phi \in [0, 1]$ (Radcliffe, 2007).
  - **Uplift curve:** $U(\phi) = \left(\frac{Y_t(\phi)}{N_t(\phi)} - \frac{Y_c(\phi)}{N_c(\phi)}\right)(N_t(\phi) + N_c(\phi))$.
  - **Normalized Qini Coefficient & AUUC:** Area between the model curve and the random baseline $x \cdot Q(1)$ divided by the area between the analytical oracle curve (negative effects allowed: treated positives first, zeros proportionally, control positives last) and the random baseline (`0.0` = random, `1.0` = oracle).
  - **Uplift@k:** Observed treatment-minus-control outcome rate in the top $k \in \{10\%, 20\%, 30\%\}$ scored users (with deterministic random tie-breaking).
- **Marginal & Paired Poisson(1) Bootstrap CIs (`src/uplift/evaluation.py`, `scripts/10_paired_comparisons.py`):** Marginal CIs use exact bin-count additivity ($\sum_{i \in \text{bin}} \text{Poisson}(1) \sim \text{Poisson}(n_{\text{bin}})$ on pre-sorted quantile bins) with `n_boot = 200`. Because models are evaluated on the exact same 13.98M rows, marginal CIs share common evaluation noise; `paired_bootstrap_diff` (`scripts/10_paired_comparisons.py`) draws `n_boot = 200` shared length-`13,979,592` `Poisson(1)` weight vectors across all models simultaneously to compute paired Qini differences vs `Propensity`. **Scope caveat:** both marginal and paired bootstrap CIs capture **evaluation-sample variance only**, holding OOF model predictions fixed (not model-training variance across refits).

---

## 6. Uplift Modeling Results

### 6.1 Primary Outcome: `visit` (Full-Data 3-Fold OOF, N = 13,979,592)

Overall `visit` rate = `0.046992` (`656,929` visits); treated = `0.048543`, control = `0.038201`, unadjusted arm diff = `0.010342`. Sources: [results/model_comparison_visit.json](results/model_comparison_visit.json), [results/paired_comparisons.json](results/paired_comparisons.json).

| Model | Qini Coefficient [95% CI] | Paired Qini Diff vs Propensity [95% CI] (`share > 0`) | AUUC [95% CI] | Uplift@10% [95% CI] | Uplift@20% [95% CI] | Uplift@30% [95% CI] | Total Fit / Pred (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `-0.001066` `[-0.003226, 0.000753]` | `-0.085837` `[-0.089336, -0.082063]` (`0.000`) | `-0.001114` `[-0.003399, 0.000807]` | `0.010740` `[0.009807, 0.011702]` | `0.010089` `[0.009393, 0.010671]` | `0.010072` `[0.009525, 0.010533]` | `0.05` / `0.06` |
| **Propensity** | `0.084771` `[0.082232, 0.087789]` | `0.000000` (ref) | `0.088746` `[0.086082, 0.091921]` | `0.051173` `[0.049008, 0.053193]` | `0.038155` `[0.036912, 0.039688]` | `0.029098` `[0.028275, 0.030079]` | `144.94` / `42.60` |
| **S-Learner** | **`0.089538`** `[0.086618, 0.092316]` | **`+0.004767`** `[+0.003300, +0.006353]` (`1.000`) | **`0.093426`** `[0.090379, 0.096323]` | **`0.062395`** `[0.060385, 0.064414]` | `0.038785` `[0.037556, 0.039842]` | `0.029182` `[0.028172, 0.029974]` | `152.41` / `76.74` |
| **T-Learner** | `0.083882` `[0.080867, 0.086821]` | `-0.000889` `[-0.004022, +0.002031]` (`0.330`) | `0.087504` `[0.084337, 0.090568]` | `0.059903` `[0.057980, 0.062295]` | `0.039184` `[0.037901, 0.040397]` | `0.029038` `[0.028217, 0.029834]` | `144.11` / `90.60` |
| **X-Learner** | `0.089231` `[0.086491, 0.092050]` | `+0.004460` `[+0.001790, +0.006956]` (`0.995`) | `0.093135` `[0.090284, 0.096111]` | `0.060459` `[0.058207, 0.062466]` | **`0.039545`** `[0.038220, 0.040622]` | **`0.029612`** `[0.028796, 0.030465]` | `376.54` / `81.14` |

On `visit`, paired Poisson(1) comparisons confirm that **S-learner** (`+0.004767`, `95% CI [+0.003300, +0.006353]`, `share > 0 = 1.000`) and **X-learner** (`+0.004460`, `[+0.001790, +0.006956]`, `share > 0 = 0.995`) outperform **Propensity** on the fixed OOF predictions, with the strongest separation in the top decile (`uplift@10%`: `0.062395` for S-learner vs `0.051173` for Propensity, `+21.9%` relative lift). **T-learner** (`0.083882`) is statistically indistinguishable from Propensity (`-0.000889`, `[-0.004022, +0.002031]`, `share > 0 = 0.330`); a plausible hypothesis is that fitting $\hat{\mu}_0$ separately on the smaller `15%` control arm adds estimation variance across middle quantiles (not directly decomposed here).

![Full-Data OOF Qini and Uplift Curves for Visit](reports/figures/qini_uplift_curves_visit.png)

### 6.2 Secondary Outcome: `conversion` (Full-Data 3-Fold OOF, N = 13,979,592)

Overall `conversion` rate = `0.002917` (`40,774` conversions); treated = `0.003089`, control = `0.001938`, unadjusted arm diff = `0.001152`. Sources: [results/model_comparison_conversion.json](results/model_comparison_conversion.json), [results/paired_comparisons.json](results/paired_comparisons.json).

| Model | Qini Coefficient [95% CI] | Paired Qini Diff vs Propensity [95% CI] (`share > 0`) | AUUC [95% CI] | Uplift@10% [95% CI] | Uplift@20% [95% CI] | Uplift@30% [95% CI] | Total Fit / Pred (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `0.003438` `[-0.005350, 0.011385]` | `-0.185787` `[-0.202529, -0.172196]` (`0.000`) | `0.003465` `[-0.005349, 0.011445]` | `0.000999` `[0.000783, 0.001209]` | `0.001001` `[0.000843, 0.001133]` | `0.001108` `[0.000986, 0.001227]` | `0.04` / `0.06` |
| **Propensity** | **`0.189225`** `[0.174690, 0.202874]` | `0.000000` (ref) | **`0.188206`** `[0.173762, 0.201716]` | **`0.008305`** `[0.007623, 0.008934]` | **`0.004949`** `[0.004604, 0.005225]` | **`0.003531`** `[0.003308, 0.003730]` | `133.24` / `36.56` |
| **S-Learner** | `0.182527` `[0.169334, 0.196008]` | `-0.006697` `[-0.010700, -0.003173]` (`0.000`) | `0.181391` `[0.168292, 0.194779]` | `0.008021` `[0.007413, 0.008635]` | `0.004870` `[0.004554, 0.005162]` | `0.003483` `[0.003280, 0.003689]` | `157.50` / `174.67` |
| **T-Learner** | `0.128011` `[0.115927, 0.138953]` | `-0.061214` `[-0.073124, -0.050948]` (`0.000`) | `0.127105` `[0.115028, 0.137964]` | `0.007293` `[0.006712, 0.007838]` | `0.004274` `[0.003948, 0.004555]` | `0.003008` `[0.002804, 0.003199]` | `363.81` / `264.70` |
| **X-Learner** | `0.156957` `[0.142838, 0.171383]` | `-0.032267` `[-0.041568, -0.023296]` (`0.000`) | `0.156138` `[0.142085, 0.170487]` | `0.007728` `[0.007073, 0.008370]` | `0.004589` `[0.004249, 0.004896]` | `0.003265` `[0.003049, 0.003485]` | `603.63` / `120.22` |

Although marginal CIs for Propensity and S-learner overlap, the paired comparison reveals that **Propensity** outperforms **S-learner** (`S - Propensity = -0.006697`, `95% CI [-0.010700, -0.003173]`, `share > 0 = 0.000`), **X-learner** (`-0.032267`), and **T-learner** (`-0.061214`) on `conversion` Qini in `100%` of paired evaluation replicates.

**Hypotheses for why Propensity wins on `conversion`:**
- *Minority-arm sparsity hypothesis:* Across 2.097M control rows, only `~4,063` conversions exist (`0.1938%`), or ~`2,709` positive control events per 3-fold training split. Subtracting noisy $\hat{\mu}_0(x)$ from $\hat{\mu}_1(x)$ may degrade ranking (`T-learner = 0.1280`, `X-learner = 0.1570`), whereas Propensity pools all `40,774` positives across both arms.
- *Baseline-lift alignment hypothesis:* In this ad-response funnel, users with higher baseline conversion intent may also exhibit larger absolute treatment lift ($\tau(x)$ positively associated with $\mu_0(x)$), making pooled baseline propensity a lower-variance proxy than explicit difference estimation. (Neither variance decomposition nor monotonicity was directly tested separately.)

![Full-Data OOF Qini and Uplift Curves for Conversion](reports/figures/qini_uplift_curves_conversion.png)

### 6.3 CausalForestDML vs Meta-Learners (`visit`, 2M Train / 2M Holdout)

Source: [results/causal_forest_visit.json](results/causal_forest_visit.json).

| Model | Qini Coefficient [95% CI] | AUUC [95% CI] | Uplift@10% | Uplift@20% | Uplift@30% | Fit / Pred (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `-0.002361` `[-0.007898, 0.001700]` | `-0.002466` `[-0.008331, 0.001820]` | `0.012316` | `0.009783` | `0.009878` | `0.00` / `0.01` |
| **Propensity** | `0.084686` `[0.076755, 0.091341]` | `0.088659` `[0.080391, 0.095617]` | `0.052145` | `0.037908` | `0.028834` | `9.36` / `6.66` |
| **S-Learner** | **`0.089242`** `[0.082456, 0.097758]` | **`0.093107`** `[0.085889, 0.102077]` | `0.061742` | **`0.038571`** | **`0.028638`** | `9.93` / `12.63` |
| **T-Learner** | `0.072735` `[0.066498, 0.079929]` | `0.075907` `[0.069437, 0.083475]` | `0.058601` | `0.036626` | `0.027383` | `10.13` / `15.94` |
| **X-Learner** | `0.080892` `[0.074080, 0.088372]` | `0.084417` `[0.077385, 0.092316]` | **`0.063228`** | `0.038281` | `0.028562` | `28.14` / `19.07` |
| **CausalForestDML** | `0.084039` `[0.076156, 0.091268]` | `0.087597` `[0.079299, 0.095147]` | `0.061446` | `0.038162` | `0.028114` | `354.85` / `10.41` |

**Key takeaway:** On `2M` training rows, `CausalForestDML` (`Qini = 0.084039 [0.076156, 0.091268]`, `uplift@10% = 0.061446`) achieves similar Qini to Propensity (`0.084686 [0.076755, 0.091341]`) and X-learner (`0.080892 [0.074080, 0.088372]`, overlapping marginal CIs; no paired bootstrap was run on the 2M holdout) and higher Qini than T-learner (`0.072735 [0.066498, 0.079929]`), while taking `35.7x` longer to fit than S-learner (`354.85s` vs `9.93s`). On holdout ATE inference, `CausalForestDML` reports `ate = 0.007200` with BLB `stderr_mean = 0.005297` (`std_point = 0.019943`, 95% CI `[-0.003182, 0.017582]`, $p = 0.1741$), compared to the unadjusted holdout difference-in-means `0.010344` (`[0.009585, 0.011102]`). Because the BLB confidence interval spans both `0` and `0.010344`, it cannot statistically distinguish between zero, adjusted values, and the unadjusted arm difference on its own.

![CausalForestDML Holdout Evaluation](reports/figures/causal_forest_holdout_visit.png)
![Qini Coefficients with 95% CIs](reports/figures/qini_coefficients_ci.png)
![Uplift at 10/20/30% Across Models](reports/figures/uplift_at_k.png)

---

## 7. CUPED / Lin (2013) / GBDT-CUPED Variance Reduction Study

### 7.1 Design (No Pre-Period Outcome History)

Criteo Uplift v2.1 provides no pre-experiment outcome history. Instead, `src/uplift/cuped.py` and `scripts/05_cuped_study.py` adjust using the 12 pre-treatment covariates `f0..f11` (`exposure` strictly excluded):
- **Diff-in-Means:** Unadjusted Welch two-sample estimator.
- **Linear CUPED:** Adjusts $Y^{\text{adj}} = Y - \hat{\theta}(X_j - \bar{X}_j)$ using the single covariate $X_j$ with highest $|\text{corr}(X_j, Y)|$, where $\hat{\theta} = \text{Cov}(Y, X_j)/\text{Var}(X_j)$.
- **Lin (2013) Regression Adjustment:** OLS fit of $Y \sim 1 + T + X_c + T \cdot X_c$ (centered covariates + treatment interactions) with Eicker-Huber-White HC1 standard errors.
- **GBDT-CUPED (CUPAC):** To avoid leakage across `200` Monte Carlo replications while keeping runtime fast (`87.44s` total), a `200`-tree LightGBM regressor $\hat{\mu}(X) = \mathbb{E}[Y \mid X]$ (no treatment indicator) was pre-fitted once on a disjoint stratified `20%` slice (`2,795,918` rows; $\text{corr}(\hat{\mu}, Y) = 0.5783$, $R^2 = 0.3345$ on the `11,183,674`-row simulation pool), and then used as the CUPED covariate $Y^{\text{adj}} = Y - \hat{\theta}(\hat{\mu}(X) - \overline{\hat{\mu}})$.

For each sample size $n \in \{50{,}000, 200{,}000\}$, we run `200` **A/A** experiments (control-only draws randomly relabeled 50/50) and `200` **A/B** experiments (50/50 balanced draws from control and treated pools). Source: [results/cuped_study.json](results/cuped_study.json).

### 7.2 Simulation Results, Monte Carlo Precision & Estimand Shift

| Sample Size $n$ | Estimator | A/B Mean Est | A/B Emp SD | Variance Red. (%) | Implied $N$ Red. (%) | A/B Coverage (vs raw `0.010342`) | A/A FPR ($\alpha=0.05$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `50,000` | **Diff-in-Means** | `0.010493` | `0.001783` | `0.00%` | `0.00%` | `0.945` | `0.050` |
| `50,000` | **Linear CUPED** | `0.008079` | `0.001586` | `20.88%` | `20.88%` | `0.705` | `0.055` |
| `50,000` | **Lin (2013)** | `0.007467` | `0.001569` | `22.56%` | `22.56%` | `0.555` | `0.055` |
| `50,000` | **GBDT-CUPED** | `0.006531` | `0.001513` | **`28.05%`** | **`28.05%`** | `0.295` | `0.035` |
| `200,000` | **Diff-in-Means** | `0.010325` | `0.000863` | `0.00%` | `0.00%` | `0.960` | `0.040` |
| `200,000` | **Linear CUPED** | `0.007952` | `0.000765` | `21.54%` | `21.54%` | `0.135` | `0.045` |
| `200,000` | **Lin (2013)** | `0.007365` | `0.000741` | `26.30%` | `26.30%` | `0.040` | `0.035` |
| `200,000` | **GBDT-CUPED** | `0.006441` | `0.000715` | **`31.33%`** | **`31.33%`** | `0.000` | `0.040` |

**Monte Carlo precision of variance reduction:** With $R = 200$ Monte Carlo replications (`cuped_study.json`), the relative standard error of each empirical variance estimate is $\sqrt{2 / (R - 1)} = \sqrt{2 / 199} \approx 10.03\%$ (~`10%`). Under paired draws on the same replicates (delta-method paired SE $\approx 100 \sqrt{2 r^2 (1 - r) / (R - 1)}$ where $r$ is the variance ratio), the Monte Carlo standard error on `Variance Red. (%)` is approximately `3.6–3.9` percentage points (`3.62–3.85` pp across `linear_cuped`, `lin_regression`, and `gbdt_cuped`; up to `~10–11` pp unpaired). Consequently, differences of a few percentage points between estimators or between $n = 50{,}000$ and $n = 200{,}000$ (e.g., `20.88%` vs `22.56%`, or `28.05%` vs `31.33%`) lie within Monte Carlo sampling noise.

![CUPED Variance Reduction and A/A Calibration](reports/figures/cuped_variance_study.png)

> [!IMPORTANT]
> **Interpreting the Estimand Shift, Model Dependence, and A/A Calibration:**
> - **Raw vs adjusted estimand:** The raw difference-in-means (`0.010342`) may be biased *if* the observed covariate imbalance (`propensity AUC = 0.50966`, control-only baseline shift `+0.002613`) reflects upstream assignment imbalance rather than post-hoc artifacts; identifying the true causal ATE from covariate adjustment requires ignorability given `f0..f11`.
> - **Model dependence (`0.00644–0.00808`):** Adjusted ATE estimates vary meaningfully across specifications (`0.006441` for GBDT-CUPED at $n=200\text{k}$ up to `0.008079` for Linear CUPED at $n=50\text{k}$). One hypothesis for why **GBDT-CUPED** sits at the low end (`0.006441–0.006531`) is that $\hat{\mu}(X)$ is pre-fitted on pooled arms (`85%` treated), so nonlinear splits may partially absorb treatment-effect heterogeneity and over-correct relative to Lin (2013) (`0.007365–0.007467`), which explicitly interacts covariates with $T$.
> - **What `ci_coverage` and `A/A FPR` actually show:** Because `cuped_study.json` evaluates `ci_coverage` against the *unadjusted* full-data arm difference (`0.010342`), tighter CIs centered around `0.0064–0.0081` exclude `0.010342` as $n$ grows. Meanwhile, **A/A experiments draw exclusively from control rows** (no arm imbalance by construction), so A/A false positive rates (`0.035–0.055`, all within the 95% MC band `[0.020, 0.080]`) do **not** prove unbiasedness under arm imbalance—they are **consistent with Type-I error calibration under the null** only.

---

## 8. DoWhy Causal Identification & Refutations

On a stratified `1,000,000`-row sample (`treatment x visit`), `src/uplift/causal.py` constructs a backdoor causal graph $X \to T$, $X \to Y$, $T \to Y$ over `f0..f11`, identifies the nonparametric ATE backdoor estimand (assuming ignorability given `f0..f11`), estimates it via linear regression and propensity score weighting, and runs `30` simulations per refuter (`subset_fraction = 0.8`). Source: [results/dowhy_refutation.json](results/dowhy_refutation.json).

| Check / Estimator | Estimated / Refuted Visit ATE | Comparison vs LR Estimate (`0.006776`) | Refuter $p$-value | Result |
| :--- | :---: | :---: | :---: | :--- |
| Unadjusted Diff-in-Means (1M sample) | `0.010344` | — | — | Raw benchmark |
| `backdoor.linear_regression` | `0.006776` | — | — | Primary DoWhy estimate |
| `backdoor.propensity_score_weighting` | `0.007752` | — | — | Secondary DoWhy estimate |
| `placebo_treatment_refuter` (permuted $T$) | `-0.000026` | Collapses to `0.39%` of original magnitude (`100.39%` sign-crossing shift) | `0.4817` | **PASS** (collapses near zero) |
| `random_common_cause` | `0.006776` | `0.002%` shift | `0.3703` | **PASS** (virtually unchanged) |
| `data_subset_refuter` (`80%` subsamples) | `0.006850` | `1.096%` shift | `0.3696` | **PASS** (stable across subsets) |

![DoWhy Refutation Summary](reports/figures/dowhy_refutation_summary.png)

Across all covariate-adjustment estimators using the same 12 covariates `f0..f11`, point estimates span the model-dependent range **`0.00644–0.00808`** (`0.0023–0.0039` below the raw `0.010342` arm difference):
- Linear CUPED (`n = 50k` / `200k` mean): **`0.00808` / `0.00795`**
- DoWhy `backdoor.propensity_score_weighting`: **`0.00775`**
- Control-only LightGBM residualization (`results/control_only_baseline.json`): **`0.00762`**
- Lin (2013) regression (`n = 50k` / `200k` mean): **`0.00747` / `0.00737`**
- DoWhy `backdoor.linear_regression`: **`0.00678`**
- GBDT-CUPED (`n = 50k` / `200k` mean): **`0.00653` / `0.00644`**

*(Note: `CausalForestDML` on the 2M holdout reports point ATE `0.00720`, but its BLB 95% CI `[-0.00318, 0.01758]` spans both `0` and `0.01034`, so it does not corroborate a specific point value on its own. Moreover, all adjusted estimators share `f0..f11` and rely on ignorability given those covariates.)*

---

## 9. Policy Simulation & Assumed ROI Frontier

> [!WARNING]
> **Illustrative Assumed Monetary Parameters:** Criteo Uplift v2.1 contains no revenue, margin, or ad-cost columns. The baseline parameters (`value_per_conversion = $50.00`, `cost_per_contact = $0.05`, a `1000:1` ratio) were chosen to be **illustrative**—at `100%` blanket targeting (`0.001152` raw conversion lift $\times \$50 = \$0.0576$/user vs `$0.0500` cost), blanket targeting roughly breaks even (`15.19%` ROI). All dollar figures and ROI percentages below are scenario assumptions, not observed business financials; see §9.2 for the sensitivity grid across ratios `200:1` to `5000:1`.

Using full-data OOF scores (`13,979,592` rows, [results/policy_simulation.json](results/policy_simulation.json)), we evaluate targeting the top $b \in \{5\%, 10\%, \dots, 100\%\}$ of users on incremental conversions, incremental visits, and assumed net value $= 50 \cdot \Delta\text{Conversions} - 0.05 \cdot \text{Contacts}$:

### 9.1 Frontier Highlights at 10%, 20%, and 100% Budgets

**Key finding:** **Propensity** achieves the **highest assumed net value and highest incremental conversions at every selective budget (`5%` through `95%`) for BOTH score sources (`visit`-scored and `conversion`-scored)**. Meanwhile, **CATE learners (`S`/`X`) win on incremental visits**—for example, at `10%` budget on `visit` scores, **S-learner** delivers `87,226.2` incremental visits vs Propensity's `71,537.1` (`+21.9%`), and at `20%` budget **X-learner** delivers `110,564.0` and **S-learner** delivers `108,440.2` vs Propensity's `106,676.9`.

| Score Source | Policy | 10% Budget Net Value [95% CI] | 20% Budget Net Value [95% CI] | 20% Inc. Conversions (% of 100% Total) | 20% Inc. Visits | Optimal Budget |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `visit` | **Random** | `$14,702.28` `[1,380, 29,181]` | `$28,228.35` `[9,256, 49,559]` | `3,360.5`* (`20.9%`) | `28,208.9` | `100%` (`$106,156.17`, `15.19%` ROI) |
| `visit` | **Propensity** | **`$497,545.23`** `[459,112, 551,845]` | **`$556,683.03`** `[516,017, 607,898]` | **`13,929.6`** (`86.5%`) | `106,676.9` | `20%` (`398.21%` assumed ROI) |
| `visit` | **S-Learner** | `$464,416.87` `[426,254, 504,842]` | `$528,229.19` `[482,280, 570,765]` | `13,360.5` (`83.0%`) | `108,440.2` | `20%` (`377.86%` assumed ROI) |
| `visit` | **X-Learner** | `$447,899.81` `[412,937, 483,797]` | `$504,360.35` `[465,888, 546,423]` | `12,883.1` (`80.0%`) | **`110,564.0`** | `20%` (`360.78%` assumed ROI) |
| `visit` | **T-Learner** | `$435,888.81` `[395,036, 473,624]` | `$479,808.51` `[441,359, 521,518]` | `12,392.1` (`77.0%`) | `109,554.1` | `20%` (`343.22%` assumed ROI) |
| `conversion` | **Random** | `$-41.65` `[-14,388, 15,981]` | `$122.08` `[-19,212, 19,196]` | `2,798.4`* (`17.4%`) | `26,335.8` | `85%` (`$118,367.41`, `19.92%` ROI) |
| `conversion` | **Propensity** | **`$510,638.82`** `[469,922, 552,597]` | **`$552,015.68`** `[510,620, 597,229]` | **`13,836.2`** (`85.9%`) | `106,544.3` | `20%` (`394.87%` assumed ROI) |
| `conversion` | **S-Learner** | `$490,729.91` `[451,471, 532,212]` | `$540,953.86` `[500,809, 580,079]` | `13,615.0` (`84.6%`) | **`110,983.7`** | `20%` (`386.96%` assumed ROI) |
| `conversion` | **X-Learner** | `$470,249.10` `[425,961, 515,107]` | `$501,716.39` `[458,380, 540,700]` | `12,830.2` (`79.7%`) | `101,227.0` | `20%` (`358.89%` assumed ROI) |
| `conversion` | **T-Learner** | `$439,855.17` `[410,089, 481,208]` | `$457,647.89` `[426,087, 495,881]` | `11,948.9` (`74.2%`) | `99,882.0` | `15%` (`$458,083.63`, `436.91%` ROI) |

*\*Note: Random's `3,360.5` (`visit`-scored) and `2,798.4` (`conversion`-scored) at 20% budget are single realised random draws; the theoretical expectation at 20% budget is `0.20 * 16,102.7 = 3,220.5` incremental conversions.*

At `100%` budget (`13,979,592` contacts, cost `$698,979.60`), every policy converges to `16,102.7` incremental conversions, `144,582.6` incremental visits, and `$106,156.17` assumed net value (`15.19%` ROI).

![Policy Frontier Net Value and Incremental Conversions](reports/figures/policy_frontier.png)

### 9.2 Sensitivity to Value/Cost Ratio

Across `value_cost_ratio` $\in \{200, 500, 1000, 2000, 5000\}$ (holding `cost_per_contact = $0.05` fixed):
- At `200:1` (`$10`/conversion), **random targeting loses money at every selective budget** (`-$26,368.89` `visit`-scored / `-$27,736.55` `conversion`-scored at 5%, `zero_budget_dominates = true`), while model-based targeting stays profitable (`$56,987.95` Propensity, `$52,375.96` S-learner at 5% budget for `conversion`-scored).
- For **Propensity** and **S-learner**, optimal budget expands monotonically with unit margin: `5%` (`200:1`) $\to$ `15%` (`500:1`) $\to$ `20%` (`1000:1`) $\to$ `25%–30%` (`2000:1`) $\to$ `45%–50%` (`5000:1`).
- **Random** reaches its optimum at `100%` budget from `2000:1` upward (as well as `1000:1` on `visit`-scored, and `85%` at `1000:1` on `conversion`-scored). At `5000:1` (`$250`/conversion), **T-learner** and **X-learner** also have their optimum at `100%` budget (equal to Random at `$3,326,699.23`, `16,102.7` incremental conversions, `475.94%` ROI), while Propensity (`45%` `conversion`-scored / `50%` `visit`-scored) and S-learner (`50%`) remain selective.
- Across all tested ratios and both score sources, **Propensity** achieves higher peak assumed net value than S-learner (`conversion`-scored difference: `+$4,611.99` at `200:1` up to `+$55,493.56` at `5000:1`; `visit`-scored difference: `+$11,892.72` at `200:1` up to `+$69,058.30` at `5000:1`).

---

## 10. Limitations & Threats to Validity

1. **Anonymized features (`f0..f11`):** Because Criteo masks feature semantics, we cannot inspect which domain signals drive the `f3`/`f6` mean shift, `f1` variance ratio (`~1.32`), and `0.50966` propensity AUC, or verify whether any feature reflects upstream logging/assignment artifacts.
2. **Pre-treatment imbalance and segment inflation:** The `+0.002613` higher predicted baseline visit probability in the treated arm can inflate observed treated-minus-control differences in high-baseline top segments, affecting Qini, AUUC, uplift@k, and policy evaluation, and potentially favouring propensity-like rankers over pure causal-contrast learners.
3. **No pre-experiment outcome history & model-dependent ATEs:** Classical CUPED uses lagged pre-period $Y_{\text{pre}}$. Here, adjustment uses pre-treatment covariates `f0..f11`; identifying the true causal ATE requires ignorability given `f0..f11`, and adjusted estimates vary from `0.00644` (GBDT-CUPED) to `0.00808` (Linear CUPED).
4. **Evaluation-only bootstrap CIs & in-sample policy selection:** Both marginal and paired Poisson(1) bootstrap CIs hold OOF scores fixed and measure evaluation-sample variance only (not model-training variance across refits). Likewise, the optimal budget and best-policy choice in Section 9 are selected on the same OOF dataset on which their net value is reported.
5. **Assumed monetary parameters:** `$50`/conversion and `$0.05`/contact are illustrative scenario assumptions. Real campaign margins, attribution windows, and ad-auction clearing prices are unobserved.
6. **85/15 treatment/control imbalance & conversion sparsity (`0.2917%`):** Control has `2.097M` rows vs `11.883M` treated (`1:5.67`), with `4,063` positive control conversions overall (`~2,709` per training fold). Separate-arm estimators (`T-learner`, Stage-1 `X-learner`) suffer higher estimation variance in $\hat{\mu}_0(x)$.
7. **Subsampling in compute-heavy stages:** Propensity AUC (`2M` rows), `CausalForestDML` (`2M` train / `2M` holdout), DoWhy (`1M` stratified rows), and CUPED MC draws (`50k`/`200k` samples from an `11.18M` pool) use stratified subsamples to respect the `24 GB` RAM / `8`-thread laptop constraint.
8. **SUTVA / interference:** Ad auctions and user-level retargeting can induce interference or frequency-capping spillovers not captured by i.i.d. row-level potential outcomes.

---

## 11. Future Work

- **Doubly robust & orthogonal learners (DR-Learner / R-Learner):** Evaluate cross-fitted DR-learner on full `13.98M` rows, combining propensity reweighting with outcome regression to adjust directly for the subtle `0.50966` imbalance and stabilize sparse `conversion` CATE estimates.
- **Two-stage hurdle uplift modeling:** Exploit the verified structural invariant `visit == 0 => conversion == 0` by decomposing $\tau_{\text{conv}}(x) = \mu_{1,\text{visit}}(x)\mathbb{P}(\text{conv}=1 \mid \text{visit}=1, T=1, x) - \mu_{0,\text{visit}}(x)\mathbb{P}(\text{conv}=1 \mid \text{visit}=1, T=0, x)$ so `conversion` learners benefit from the `16x` denser `visit` signal.
- **CATE calibration & nested policy evaluation:** Apply isotonic or Venn-Abers calibration to predicted $\hat{\tau}(x)$ and evaluate budget/policy selection on a held-out fold separate from the OOF fold used for model selection.
- **Upstream imbalance audit:** In a production setting with unmasked logs, trigger an SRM-style root-cause investigation on the assignment/logging pipeline behind the `f3`/`f6` shift, `f1` variance ratio, and `0.50966` propensity AUC.

---

## 12. References

1. **Austin, P. C. (2009).** Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. *Statistics in Medicine*, 28(25), 3083–3107.
2. **Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018).** Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
3. **Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013).** Improving the sensitivity of online controlled experiments by utilizing pre-experiment data. *Proceedings of the Sixth ACM International Conference on Web Search and Data Mining (WSDM)*, 123–132.
4. **Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018).** A Large Scale Benchmark for Uplift Modeling. *Proceedings of the AdKDD & TargetAd Workshop, KDD 2018*.
5. **Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., et al. (2021).** *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling* (Criteo Uplift Prediction Dataset v2.1). arXiv:2111.10106.
6. **Freedman, D. A. (2008).** On regression adjustments to experimental data. *Advances in Applied Mathematics*, 40(2), 180–193.
7. **Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019).** Metalearners for estimating heterogeneous treatment effects using machine learning. *Proceedings of the National Academy of Sciences (PNAS)*, 116(10), 4156–4165.
8. **Lin, W. (2013).** Agnostic notes on regression adjustments to experimental data: Reexamining Freedman's critique. *The Annals of Applied Statistics*, 7(1), 295–318.
9. **Radcliffe, N. J. (2007).** Using control groups to target on predicted lift: Building and evaluating uplift models. *Direct Marketing Analytics Journal*, 1, 14–21.
10. **Wager, S., & Athey, S. (2018).** Estimation and inference of heterogeneous treatment effects using random forests. *Journal of the American Statistical Association*, 113(523), 1228–1242.
