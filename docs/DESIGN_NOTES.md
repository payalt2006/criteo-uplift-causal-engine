# Design Notes (`criteo-uplift-causal-engine`)

This document records the engineering, statistical, and causal-inference design decisions made across the pipeline, the alternatives considered, and worked numerical examples of the evaluation and variance-reduction metrics.

---

## 1. Design Decisions & Alternatives Considered

| Component | Decision Made | Rationale | Alternatives Considered |
| :--- | :--- | :--- | :--- |
| **Storage & Ingestion** (`src/uplift/data.py`) | Polars streaming `scan_csv` $\to$ `sink_parquet` (`zstd`), `Float32` features + `Int8` flags (`297.0 MiB` gz $\to$ `113.55 MiB` Parquet) | Fits 13.98M rows comfortably inside 24 GB RAM and enables fast column-pruned reads. | Pandas `read_csv` (high peak RAM on ~3 GB raw CSV); `Float64` (doubles feature array memory from ~671 MB to ~1.34 GB). |
| **Leakage Guard** (`validate_feature_columns`) | Explicit runtime `ValueError` if post-treatment `exposure` enters any feature list (`models`, `checks`, `cuped`, `causal`), enforced by unit tests. | `exposure` is `0.0` for all control rows and `3.6037%` for treated rows; including it leaks treatment assignment and post-treatment compliance. | Manual column slicing at each call site (error-prone under refactoring). |
| **Experiment Validity** (`src/uplift/checks.py`, `scripts/09_control_only_baseline_check.py`) | Combine $\chi^2$ SRM (vs `0.85`), equal-weight pooled-SD SMD (`< 0.10`), 5-fold LightGBM propensity ROC-AUC (`2M` sample), and a reproducible control-only LightGBM baseline check (`1.05M` train / `12.93M` eval). | SRM against configured `0.85` ($p=0.9989$) is nearly uninformative because Criteo's true assignment ratio is unpublished; marginal SMD misses variance differences (e.g., `f1` treated/control variance ratio `~1.32`); LightGBM propensity AUC detects multivariate imbalance (`0.5097 [0.5086, 0.5108]`), and the control-only model quantifies its outcome-predictive shift (`+0.00261`). | Relying solely on SRM + marginal SMDs (misses the `f1` variance ratio and `+0.00261` baseline shift) or $N$-weighted SD in SMD (lets the 85% treated arm mask control variance). |
| **Fixed Hyperparameters** (`configs/default.yaml`) | Shared LightGBM parameters (`n_estimators=300`, `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=1000`, `n_jobs=8`) across Propensity, S-, T-, and X-learners. | Isolates estimator architecture differences rather than tuning compute; respects the 8-thread budget without hyperparameter sweeps. | Per-learner hyperparameter optimization (confounds estimator structure with tuning budget and increases runtime/overfitting risk). |
| **X-Learner Weighting** (`src/uplift/models.py`) | Constant empirical propensity $g(x) = \hat{e} \approx 0.85$ in $\hat{\tau}_X(x) = g\hat{\tau}_0(x) + (1-g)\hat{\tau}_1(x)$. | `SMD < 0.1` on all features while propensity AUC `0.5097` indicates a small imbalance; Stage-1 models $\hat{\mu}_1(x), \hat{\mu}_0(x)$ already condition on $X$, and using constant $\hat{e}$ as the Stage-2 design propensity avoids injecting propensity-model variance into the weighting while giving `85%` weight to $\hat{\tau}_0$ (backed by 11.88M treated rows). | Plug-in LightGBM $\hat{e}(x)$ in Stage-2 weights or `0.5/0.5` weighting (ignores the 5.67:1 arm ratio). |
| **Causal Forest Scale** (`src/uplift/models.py`, `scripts/04_causal_forest.py`) | `CausalForestDML` on stratified `2M` train / `2M` holdout with 2-fold LightGBM nuisances (outcome and propensity), `n_estimators=200`, `min_samples_leaf=500`, BLB inference. | Honest forests with BLB inference scale super-linearly in RAM/CPU; `2M/2M` finishes in `511.38s` and enables apples-to-apples holdout comparison against S/T/X on the same split. Using LightGBM `model_t` allows Robinson residualization $T - \hat{e}(X)$ to adjust for the small `0.5097` covariate imbalance. | Fitting on all 13.98M rows (exceeds 24 GB RAM / practical runtime) or `DummyClassifier` constant propensity (skips orthogonalizing treatment residuals against covariate imbalance). |
| **Vectorized & Paired Bootstrap** (`src/uplift/evaluation.py`, `scripts/10_paired_comparisons.py`) | Single tie-safe descending sort + 100 quantile bins + exact bin-collapsed `Poisson(1)` bootstrap (`n_boot=200`) for marginal CIs, plus shared-weight `paired_bootstrap_diff` via `np.bincount`. | $\sum_{i \in \text{bin}} \text{Poisson}(1) \sim \text{Poisson}(n_{\text{bin}})$ is exact for marginal bin-aggregated metrics (`~0.64 MB` for `200 x 100 x 4` int64), and `np.bincount` with shared per-row `Poisson(1)` weights pairs evaluation noise across models in `~2 min` per outcome on 13.98M rows. | Naive row-level resampling (`13.98M x 200` sorts would take hours and exhaust memory); comparing marginal CIs alone (ignores positive correlation across models on the same evaluation rows). |
| **CUPED Without Pre-Period** (`src/uplift/cuped.py`) | Pre-treatment covariates `f0..f11` for Linear CUPED, Lin (2013), and GBDT-CUPED (CUPAC), pre-fitting $\hat{\mu}(X)$ once on a disjoint stratified `20%` slice (`2.80M` rows) before `200` MC reps on the `11.18M` pool. | Criteo lacks lagged $Y_{\text{pre}}$, so pre-treatment covariates provide $R^2 = 0.3345$ signal. Disjoint pre-fitting prevents overfitting leakage across reps without repeating 200 GBDT fits per sample size. Note: pooled-arm $\hat{\mu}(X)$ may absorb treatment heterogeneity and over-correct (a hypothesis). | In-sample GBDT prediction (overfits $Y$ and inflates A/A Type-I error) or unweighted additive ANCOVA (Freedman 2008 finite-sample bias and invalid asymptotic SEs under heterogeneity). |
| **DoWhy Stratification & Refuters** (`src/uplift/causal.py`) | Stratified `1M` sample (`treatment x visit`), backdoor LR + PSW estimators, 30 simulations each for placebo, random common cause, and 80% subset refuters. | Full 14M rows with 90 refutation fits in pandas/DoWhy is slow; `1M` stratified sample runs in `116.03s` and preserves exact arm/outcome rates (`diff_in_means = 0.010344`). | Skipping refutations or using an unstratified small sample. |
| **Policy Economics** (`src/uplift/policy.py`) | Illustrative *assumed* parameters (`$50`/conv, `$0.05`/contact, where blanket targeting roughly breaks even) + sensitivity grid over `value_cost_ratio` $\in [200, 5000]$. | Criteo has no revenue or media-cost columns; sensitivity analysis reveals whether selective targeting and model rankings hold across unit-margin regimes. | Reporting a single arbitrary ROI without sensitivity bounds or explicit assumption labels. |

---

## 2. Metric Definitions & Worked Examples

### 2.1 Standardized Mean Difference (Pooled SD)

$$\text{SMD}_j = \frac{\bar{X}_{j, \text{treat}} - \bar{X}_{j, \text{ctrl}}}{\sqrt{\frac{s_{j, \text{treat}}^2 + s_{j, \text{ctrl}}^2}{2}}}$$

- **Equal-weight variance pooling:** Weighting variances by $n_t, n_c$ in an `85/15` split lets the `85%` treated arm dominate the denominator. Equal-weight pooling follows Austin (2009). Note that SMD summarizes marginal means only and misses higher-moment differences such as `f1`'s `~1.32x` variance ratio.
- **Worked example:** Suppose treated feature $f_3$ has $\bar{X}_t = 4.0, s_t = 1.2$ and control has $\bar{X}_c = 4.2, s_c = 1.0$. Then $SD_{\text{pooled}} = \sqrt{(1.44 + 1.00)/2} = \sqrt{1.22} \approx 1.1045$, and $\text{SMD} = (4.0 - 4.2)/1.1045 \approx -0.1811$ (flagged since $|\text{SMD}| > 0.10$).

### 2.2 Qini Curve, Uplift Curve, Qini Coefficient, AUUC, and Uplift@k

Sort $N$ units descending by predicted score $\hat{\tau}_i$ (with seeded random tie-breaking). At fraction $\phi = k/N$ (first $k$ users containing $N_t$ treated with $Y_t$ outcomes, and $N_c$ control with $Y_c$ outcomes):

- **Qini gain (Radcliffe 2007):** $Q(\phi) = Y_t(\phi) - Y_c(\phi)\frac{N_t(\phi)}{N_c(\phi)}$.
- **Uplift gain:** $U(\phi) = \left(\frac{Y_t(\phi)}{N_t(\phi)} - \frac{Y_c(\phi)}{N_c(\phi)}\right)\bigl(N_t(\phi) + N_c(\phi)\bigr)$.
- **Uplift@k:** $\frac{Y_t(k)}{N_t(k)} - \frac{Y_c(k)}{N_c(k)}$.
- **Normalization:** Subtract the random diagonal $Q_{\text{rand}}(\phi) = \phi \cdot Q(1)$ and divide by the area between the analytical oracle curve (ranking $(T=1, Y=1)$ first, $Y=0$ proportionally in the middle, $(T=0, Y=1)$ last) and the random diagonal:
  $$\text{QiniCoeff} = \frac{\int_0^1 \bigl(Q(\phi) - Q_{\text{rand}}(\phi)\bigr)\,d\phi}{\int_0^1 \bigl(Q_{\text{oracle}}(\phi) - Q_{\text{rand}}(\phi)\bigr)\,d\phi}$$

**4-row worked example:** Suppose $N=4$ users sorted descending by score are:
1. $(T=1, Y=1)$
2. $(T=0, Y=0)$
3. $(T=1, Y=0)$
4. $(T=0, Y=1)$

Here $N_t^{\text{tot}}=2, N_c^{\text{tot}}=2, Y_t^{\text{tot}}=1, Y_c^{\text{tot}}=1$, so $Q(1) = 1 - 1\cdot(2/2) = 0$ (overall ATE $= 0$).
- At $\phi = 0.50$ (top 2 users: row 1 and row 2): $N_t=1, Y_t=1, N_c=1, Y_c=0$.
  - $Q(0.5) = 1 - 0\cdot(1/1) = 1.0$.
  - $U(0.5) = (1/1 - 0/1)\cdot 2 = 2.0$.
  - $\text{Uplift@50\%} = 1/1 - 0/1 = 1.0$.
- Trapezoidal area above $Q_{\text{rand}}(\phi)=0$ across $\phi \in \{0, 0.5, 1.0\}$ where $Q = [0, 1, 0]$: $\text{Area}_{\text{model}} = 0.5 \times 1 = 0.5$.
- Because `(T=1,Y=1), (T=0,Y=0), (T=1,Y=0), (T=0,Y=1)` is also the oracle ordering, $\text{Area}_{\text{oracle}} = 0.5$ and $\text{QiniCoeff} = 0.5 / 0.5 = 1.0$.

### 2.3 Linear CUPED, Lin (2013), and GBDT-CUPED

Given any pre-treatment covariate $Z_i$ (best single feature $X_{i,j}$ or out-of-sample $\hat{\mu}(X_i)$):

$$Y_i^{\text{adj}} = Y_i - \hat{\theta}\,(Z_i - \bar{Z}), \qquad \hat{\theta} = \frac{\widehat{\text{Cov}}(Y, Z)}{\widehat{\text{Var}}(Z)}, \qquad \text{VarRed} \approx \text{Corr}(Y, Z)^2$$

For **Lin (2013)**, we fit OLS $Y \sim 1 + T + X_c + T \cdot X_c$ with centered covariates $X_c = X - \bar{X}$ and Eicker-Huber-White HC1 standard errors, avoiding the finite-sample bias and invalid asymptotic OLS standard errors of additive ANCOVA (`y ~ t + X`) under treatment heterogeneity and unequal arm sizes (Freedman, 2008).

**4-row worked example:** Suppose $Z = [0, 2, 0, 2]$ ($\bar{Z}=1$, $\text{Var}_s(Z) = 4/3$) and $Y = [0, 1, 0, 1]$ ($\text{Cov}_s(Y, Z) = 2/3$). Then $\hat{\theta} = (2/3)/(4/3) = 0.5$, and $Y^{\text{adj}} = [0 - 0.5(-1), 1 - 0.5(1), \dots] = [0.5, 0.5, 0.5, 0.5]$, reducing residual variance to zero.

### 2.4 Policy Net Value & ROI

At budget fraction $b$ ($C = bN$ contacts):

$$\widehat{\Delta\text{Conv}}(b) = C \cdot \left(\frac{Y_{t,\text{conv}}(b)}{N_t(b)} - \frac{Y_{c,\text{conv}}(b)}{N_c(b)}\right), \quad \text{NetValue}(b) = v \cdot \widehat{\Delta\text{Conv}}(b) - c \cdot C, \quad \text{ROI\%}(b) = 100 \cdot \frac{\text{NetValue}(b)}{c \cdot C}$$

**Worked example:** With $N=100{,}000$, $b=0.20$ ($C=20{,}000$), `conv_uplift = 0.005`, assumed $v=\$50, c=\$0.05$: $\widehat{\Delta\text{Conv}} = 20{,}000 \times 0.005 = 100$; Gross $= \$5{,}000$; Cost $= \$1{,}000$; Net Value $= \$4{,}000$; ROI $= 400\%$.
