# Numbers Audit (`README.md` and `REPORT.md` vs `results/*.json`)

Every empirical number reported in `README.md` and `REPORT.md` is verified below against its exact JSON artifact and key path in `results/`.

## 1. Dataset Summary (`results/data_summary.json`)

| Reported Value | Exact JSON Value | Source File & Key Path |
| :--- | :--- | :--- |
| `13,979,592` rows | `13979592` | `data_summary.json -> row_count` |
| `11,882,655` treated (`85.0000%`) | `11882655` / `0.8500001287591226` | `data_summary.json -> counts_by_arm.treatment`, `treatment_share` |
| `2,096,937` control (`15.0000%`) | `2096937` | `data_summary.json -> counts_by_arm.control` |
| `0.046992` (`4.6992%`) overall visit rate | `0.046992000911042324` | `data_summary.json -> visit_rate_overall` |
| `0.038201` (`3.8201%`) control visit rate | `0.03820095691954503` | `data_summary.json -> visit_rate_by_arm.control` |
| `0.048543` (`4.8543%`) treatment visit rate | `0.048543360048743316` | `data_summary.json -> visit_rate_by_arm.treatment` |
| `0.002917` (`0.2917%`) overall conversion rate | `0.002916680257907384` | `data_summary.json -> conversion_rate_overall` |
| `0.001938` (`0.1938%`) control conversion rate | `0.0019375880152813366` | `data_summary.json -> conversion_rate_by_arm.control` |
| `0.003089` (`0.3089%`) treatment conversion rate | `0.0030894610674129645` | `data_summary.json -> conversion_rate_by_arm.treatment` |
| `0.030631` (`3.0631%`) overall exposure rate | `0.03063122299992732` | `data_summary.json -> exposure_rate_overall` |
| `0.000000` control exposure rate | `0.0` | `data_summary.json -> exposure_rate_by_arm.control` |
| `0.036037` (`3.6037%`) treatment exposure rate | `0.036036727482199896` | `data_summary.json -> exposure_rate_by_arm.treatment` |
| `0` total nulls | `0` | `data_summary.json -> total_nulls` |
| `297.0 MiB` (`311,422,618` bytes) raw `.csv.gz` | `297.0` / `311422618` | `data_summary.json -> file_sizes.raw_gz_mb`, `raw_gz_bytes` |
| `113.55 MiB` (`119,065,949` bytes) Parquet | `113.55` / `119065949` | `data_summary.json -> file_sizes.parquet_mb`, `parquet_bytes` |

## 2. Validity & Balance Checks (`results/validity_checks.json`)

| Reported Value | Exact JSON Value | Source File & Key Path |
| :--- | :--- | :--- |
| `0.85000013` observed vs `0.85` expected | `0.8500001287591226` / `0.85` | `validity_checks.json -> srm.observed_treat_share`, `srm.expected_treat_share` |
| $\chi^2 = 1.82 \times 10^{-6}$, $p = 0.9989$, `srm_detected = false` | `1.817775848947767e-06` / `0.9989242531217909` / `false` | `validity_checks.json -> srm.chi2_statistic`, `srm.p_value`, `srm.srm_detected` |
| `max \|SMD\| = 0.048836` (`0.0488`), `flagged_features = []` | `0.04883634026324` / `[]` | `validity_checks.json -> smd.max_abs_smd`, `smd.flagged_features` |
| `f3` SMD `-0.0488`, `f6` SMD `-0.0404`, `f5` SMD `-0.0306` | `-0.04883634026324`, `-0.04044806888649275`, `-0.030556830660414907` | `validity_checks.json -> smd.per_feature.<col>.smd` |
| `f1` variance ratio `1.32` (`std_treat = 0.10669`, `std_ctrl = 0.09299`) | `(0.10669345575008565 / 0.09298994899172074)^2 = 1.316456` | `validity_checks.json -> smd.per_feature.f1.std_treat`, `std_ctrl` |
| Propensity AUC `0.50966` (`0.5097`) `[0.50857, 0.51075]` (`[0.5086, 0.5108]`) on `2,000,000` rows | `0.5096629061515298`, `[0.5085746133621274, 0.5107537462390958]`, `2000000` | `validity_checks.json -> propensity_auc.oof_auc`, `ci_low`, `ci_high`, `sample_rows` |
| `11,583` duplicates in `1,000,000` rows (`0.011583` / `1.1583%`) | `11583` / `1000000` / `0.011583` | `validity_checks.json -> data_quality.duplicates.*` |
| `0` violations of `visit == 0 => conversion == 0` | `0` (`passed: true`) | `validity_checks.json -> data_quality.visit_zero_implies_conversion_zero` |
| `f0` `2,181,959` unique, `f2` `808,663`, `f7` `622,143`, `f10` `483,634`; `f1` `60`, `f5` `132`, `f11` `136` | `2181959`, `808663`, `622143`, `483634`, `60`, `132`, `136` | `validity_checks.json -> data_quality.value_ranges.<col>.n_unique` |

## 3. Control-Only Baseline Check (`results/control_only_baseline.json`)

| Reported Value | Exact JSON Value | Source Key Path (`control_only_baseline.json -> ...`) |
| :--- | :--- | :--- |
| Train `1,048,468` ctrl rows; Eval `1,048,469` ctrl + `11,882,655` treat = `12,931,124` unseen rows; runtime `112.53 s` (`1.88 min`) | `1048468`, `1048469`, `11882655`, `12931124`, `112.529` | `run_metadata.control_train_rows`, `control_eval_rows`, `treated_eval_rows`, `eval_total_rows`, `total_runtime_s` |
| Treated mean pred `0.040829` (`0.04083`), Control mean pred `0.038215` (`0.03822`) | `0.0408285032522185`, `0.03821545025722457` | `results.mean_pred_treated`, `results.mean_pred_control` |
| Predicted baseline diff `+0.002613` (`+0.00261`) `[+0.002393, +0.002779]` (`[+0.00239, +0.00278]`) | `0.002613052994993925`, `[0.002392657088176245, 0.0027792532685648424]` | `results.pred_diff.estimate`, `ci_low`, `ci_high` |
| Unseen raw diff `+0.010233` (`+0.01023`) `[+0.009845, +0.010594]` | `0.010233214493652991`, `[0.009845408437164397, 0.010594489945240584]` | `results.raw_diff.estimate`, `ci_low`, `ci_high` |
| Residualized diff (`y - p`) `+0.007620` (`+0.00762`) `[+0.007334, +0.007919]` | `0.007620161498659063`, `[0.007334433996891561, 0.007918587279705736]` | `results.residualized_diff.estimate`, `ci_low`, `ci_high` |

## 4. Full-Data OOF `visit` Comparison (`results/model_comparison_visit.json`)

| Reported Value | Exact JSON Value | Source Key Path (`model_comparison_visit.json -> ...`) |
| :--- | :--- | :--- |
| `656,929` visits, raw diff `0.010342` (`1.0342 pp`), runtime `1,215.89 s` (`20.26 min`) | `656929`, `0.010342403129198284`, `1215.885` | `run_metadata.outcome_count`, `ate`, `total_runtime_s` |
| **Random:** Qini `-0.001066` `[-0.003226, 0.000753]`, AUUC `-0.001114` `[-0.003399, 0.000807]`, u@10 `0.010740` `[0.009807, 0.011702]`, u@20 `0.010089` `[0.009393, 0.010671]`, u@30 `0.010072` `[0.009525, 0.010533]`, fit/pred `0.05`/`0.06`s | `-0.001066178280090991`, `-0.0011142628462523345`, `0.010740477256963317`, `0.010089302290288281`, `0.010072280561321825`, `0.0481`/`0.063` | `models.random.oof_metrics.*`, `models.random.timing` |
| **Propensity:** Qini `0.084771` `[0.082232, 0.087789]`, AUUC `0.088746` `[0.086082, 0.091921]`, u@10 `0.051173` `[0.049008, 0.053193]`, u@20 `0.038155` `[0.036912, 0.039688]`, u@30 `0.029098` `[0.028275, 0.030079]`, fit/pred `144.94`/`42.60`s | `0.08477061852901319`, `0.08874626760779586`, `0.05117255298079565`, `0.038154527902025726`, `0.029098144202113707`, `144.939`/`42.6017` | `models.propensity.oof_metrics.*`, `models.propensity.timing` |
| **S-Learner:** Qini `0.089538` `[0.086618, 0.092316]`, AUUC `0.093426` `[0.090379, 0.096323]`, u@10 `0.062395` `[0.060385, 0.064414]`, u@20 `0.038785` `[0.037556, 0.039842]`, u@30 `0.029182` `[0.028172, 0.029974]`, fit/pred `152.41`/`76.74`s | `0.08953785435459524`, `0.093426...`, `0.062395...`, `0.038785...`, `0.029182...`, `152.4094`/`76.7383` | `models.s_learner.oof_metrics.*`, `models.s_learner.timing` |
| **T-Learner:** Qini `0.083882` `[0.080867, 0.086821]`, AUUC `0.087504` `[0.084337, 0.090568]`, u@10 `0.059903` `[0.057980, 0.062295]`, u@20 `0.039184` `[0.037901, 0.040397]`, u@30 `0.029038` `[0.028217, 0.029834]`, fit/pred `144.11`/`90.60`s | `0.08388189769511158`, `0.087504...`, `0.059903...`, `0.039184...`, `0.029038...`, `144.1053`/`90.5971` | `models.t_learner.oof_metrics.*`, `models.t_learner.timing` |
| **X-Learner:** Qini `0.089231` `[0.086491, 0.092050]`, AUUC `0.093135` `[0.090284, 0.096111]`, u@10 `0.060459` `[0.058207, 0.062466]`, u@20 `0.039545` `[0.038220, 0.040622]`, u@30 `0.029612` `[0.028796, 0.030465]`, fit/pred `376.54`/`81.14`s | `0.08923099819310443`, `0.093135...`, `0.060459...`, `0.039545...`, `0.029612...`, `376.5424`/`81.143` | `models.x_learner.oof_metrics.*`, `models.x_learner.timing` |

## 5. Full-Data OOF `conversion` Comparison (`results/model_comparison_conversion.json`)

| Reported Value | Exact JSON Value | Source Key Path (`model_comparison_conversion.json -> ...`) |
| :--- | :--- | :--- |
| `40,774` conversions, raw diff `0.001152` (`0.1152 pp`), runtime `1,943.01 s` (`32.38 min`) | `40774`, `0.0011518730521316279`, `1943.008` | `run_metadata.outcome_count`, `ate`, `total_runtime_s` |
| **Random:** Qini `0.003438` `[-0.005350, 0.011385]`, AUUC `0.003465` `[-0.005349, 0.011445]`, u@10 `0.000999` `[0.000783, 0.001209]`, u@20 `0.001001` `[0.000843, 0.001133]`, u@30 `0.001108` `[0.000986, 0.001227]`, fit/pred `0.04`/`0.06`s | `0.0034378010997818224`, `0.0034651640291294954`, `0.0009994041630110818`, `0.0010008732778299134`, `0.0011081147706390412`, `0.0434`/`0.0604` | `models.random.oof_metrics.*`, `models.random.timing` |
| **Propensity:** Qini `0.189225` `[0.174690, 0.202874]`, AUUC `0.188206` `[0.173762, 0.201716]`, u@10 `0.008305` `[0.007623, 0.008934]`, u@20 `0.004949` `[0.004604, 0.005225]`, u@30 `0.003531` `[0.003308, 0.003730]`, fit/pred `133.24`/`36.56`s | `0.189225...`, `0.188206...`, `0.008305...`, `0.004949...`, `0.003531...`, `133.2353`/`36.5616` | `models.propensity.oof_metrics.*`, `models.propensity.timing` |
| **S-Learner:** Qini `0.182527` `[0.169334, 0.196008]`, AUUC `0.181391` `[0.168292, 0.194779]`, u@10 `0.008021` `[0.007413, 0.008635]`, u@20 `0.004870` `[0.004554, 0.005162]`, u@30 `0.003483` `[0.003280, 0.003689]`, fit/pred `157.50`/`174.67`s | `0.182527...`, `0.181391...`, `0.008021...`, `0.004870...`, `0.003483...`, `157.5037`/`174.6658` | `models.s_learner.oof_metrics.*`, `models.s_learner.timing` |
| **T-Learner:** Qini `0.128011` `[0.115927, 0.138953]`, AUUC `0.127105` `[0.115028, 0.137964]`, u@10 `0.007293` `[0.006712, 0.007838]`, u@20 `0.004274` `[0.003948, 0.004555]`, u@30 `0.003008` `[0.002804, 0.003199]`, fit/pred `363.81`/`264.70`s | `0.128011...`, `0.127105...`, `0.007293...`, `0.004274...`, `0.003008...`, `363.8102`/`264.7019` | `models.t_learner.oof_metrics.*`, `models.t_learner.timing` |
| **X-Learner:** Qini `0.156957` `[0.142838, 0.171383]`, AUUC `0.156138` `[0.142085, 0.170487]`, u@10 `0.007728` `[0.007073, 0.008370]`, u@20 `0.004589` `[0.004249, 0.004896]`, u@30 `0.003265` `[0.003049, 0.003485]`, fit/pred `603.63`/`120.22`s | `0.156957...`, `0.156138...`, `0.007728...`, `0.004589...`, `0.003265...`, `603.6291`/`120.2238` | `models.x_learner.oof_metrics.*`, `models.x_learner.timing` |

## 6. Paired Qini Comparisons vs Propensity (`results/paired_comparisons.json`)

| Reported Value | Exact JSON Value | Source Key Path (`paired_comparisons.json -> ...`) |
| :--- | :--- | :--- |
| `200` shared Poisson(1) reps, `13,979,592` rows, total runtime `241.86 s` (`4.03 min`) | `200`, `13979592`, `241.863` | `run_metadata.n_bootstrap`, `by_outcome.<o>.row_count`, `run_metadata.total_runtime_s` |
| `visit` **Random - Propensity:** `-0.085837` `[-0.089336, -0.082063]`, `share > 0 = 0.000` | `-0.08583679680910418`, `[-0.08933564748531146, -0.08206266602665596]`, `0.0` | `by_outcome.visit.comparisons.random.*` |
| `visit` **S-Learner - Propensity:** `+0.004767` `[+0.003300, +0.006353]`, `share > 0 = 1.000` | `0.004767235825582056`, `[0.003300079429605938, 0.006353113008624782]`, `1.0` | `by_outcome.visit.comparisons.s_learner.*` |
| `visit` **T-Learner - Propensity:** `-0.000889` `[-0.004022, +0.002031]`, `share > 0 = 0.330` | `-0.00088872083390161`, `[-0.004022330797217128, 0.0020314233743646375]`, `0.33` | `by_outcome.visit.comparisons.t_learner.*` |
| `visit` **X-Learner - Propensity:** `+0.004460` `[+0.001790, +0.006956]`, `share > 0 = 0.995` | `0.004460379664091241`, `[0.0017896592870945078, 0.006956056514560202]`, `0.995` | `by_outcome.visit.comparisons.x_learner.*` |
| `conversion` **Random - Propensity:** `-0.185787` `[-0.202529, -0.172196]`, `share > 0 = 0.000` | `-0.18578700948731805`, `[-0.20252858160717277, -0.17219586077507412]`, `0.0` | `by_outcome.conversion.comparisons.random.*` |
| `conversion` **S-Learner - Propensity:** `-0.006697` `[-0.010700, -0.003173]`, `share > 0 = 0.000` | `-0.006697421931961406`, `[-0.010700066195089817, -0.003172506199059048]`, `0.0` | `by_outcome.conversion.comparisons.s_learner.*` |
| `conversion` **T-Learner - Propensity:** `-0.061214` `[-0.073124, -0.050948]`, `share > 0 = 0.000` | `-0.06121417878872629`, `[-0.07312350351980038, -0.05094846955927313]`, `0.0` | `by_outcome.conversion.comparisons.t_learner.*` |
| `conversion` **X-Learner - Propensity:** `-0.032267` `[-0.041568, -0.023296]`, `share > 0 = 0.000` | `-0.03226740297380043`, `[-0.04156780716137848, -0.023296392716015836]`, `0.0` | `by_outcome.conversion.comparisons.x_learner.*` |

## 7. Causal Forest DML 2M/2M Holdout (`results/causal_forest_visit.json`)

| Reported Value | Exact JSON Value | Source Key Path (`causal_forest_visit.json -> ...`) |
| :--- | :--- | :--- |
| Train `2,000,000`, Holdout `2,000,000`, runtime `511.38 s` (`8.52 min`) | `2000000`, `2000000`, `511.382` | `run_metadata.train_rows`, `holdout_rows`, `total_runtime_s` |
| CausalForest ATE `0.007200` `[-0.003182, 0.017582]`, `stderr_mean = 0.005297`, `std_point = 0.019943`, `p = 0.1741` | `0.007200114096345415`, `[-0.003182023240191253, 0.017582251432882084]`, `0.005297106180740893`, `0.019943160885939205`, `0.17406603541479204` | `ate_comparison.causal_forest_ate_inference.*` |
| Holdout diff-in-means `0.010344` `[0.009585, 0.011102]` | `0.01034352941176471`, `[0.00958535186421456, 0.01110170695931486]` | `ate_comparison.holdout_diff_in_means.*` |
| **Random:** Qini `-0.002361` `[-0.007898, 0.001700]`, AUUC `-0.002466` `[-0.008331, 0.001820]`, u@10/20/30 `0.012316`/`0.009783`/`0.009878` | `-0.002361142509916489`, `-0.0024660157952365`, `0.012316`, `0.009783`, `0.009878` | `models.random.metrics.*` |
| **Propensity:** Qini `0.084686` `[0.076755, 0.091341]`, AUUC `0.088659` `[0.080391, 0.095617]`, u@10/20/30 `0.052145`/`0.037908`/`0.028834`, fit/pred `9.36`/`6.66`s | `0.084686...`, `0.088659...`, `0.052145...`/`0.037908...`/`0.028834...`, `9.3616`/`6.6606` | `models.propensity.metrics.*`, `models.propensity.timing` |
| **S-Learner:** Qini `0.089242` `[0.082456, 0.097758]`, AUUC `0.093107` `[0.085889, 0.102077]`, u@10/20/30 `0.061742`/`0.038571`/`0.028638`, fit/pred `9.93`/`12.63`s | `0.089242...`, `0.093107...`, `0.061742...`/`0.038571...`/`0.028638...`, `9.9308`/`12.6301` | `models.s_learner.metrics.*`, `models.s_learner.timing` |
| **T-Learner:** Qini `0.072735` `[0.066498, 0.079929]`, AUUC `0.075907` `[0.069437, 0.083475]`, u@10/20/30 `0.058601`/`0.036626`/`0.027383`, fit/pred `10.13`/`15.94`s | `0.07273452591772935`, `0.07590699100679495`, `0.058601...`/`0.036626...`/`0.027383...`, `10.1303`/`15.9355` | `models.t_learner.metrics.*`, `models.t_learner.timing` |
| **X-Learner:** Qini `0.080892` `[0.074080, 0.088372]`, AUUC `0.084417` `[0.077385, 0.092316]`, u@10/20/30 `0.063228`/`0.038281`/`0.028562`, fit/pred `28.14`/`19.07`s | `0.08089225240736805`, `0.08441729172782597`, `0.063228...`/`0.038281...`/`0.028562...`, `28.1361`/`19.0687` | `models.x_learner.metrics.*`, `models.x_learner.timing` |
| **CausalForestDML:** Qini `0.084039` `[0.076156, 0.091268]`, AUUC `0.087597` `[0.079299, 0.095147]`, u@10/20/30 `0.061446`/`0.038162`/`0.028114`, fit/pred `354.85`/`10.41`s | `0.08403899527952624`, `0.08759740351506441`, `0.061446...`/`0.038162...`/`0.028114...`, `354.8528`/`10.4055` | `models.causal_forest.metrics.*`, `models.causal_forest.timing` |

## 8. CUPED / Lin / GBDT-CUPED Study (`results/cuped_study.json`)

| Reported Value | Exact JSON Value | Source Key Path (`cuped_study.json -> ...`) |
| :--- | :--- | :--- |
| Pre-fit rows `2,795,918`, Pool `11,183,674`, full ATE `0.010342`, `R = 200`, runtime `87.44 s` (`1.46 min`) | `2795918`, `11183674`, `0.010342403129198284`, `200`, `87.44` | `run_metadata.prefit_holdout_rows`, `simulation_pool_rows`, `full_data_ate`, `n_reps`, `total_runtime_s` |
| GBDT $\text{corr}(\hat{\mu}, y) = 0.5783$, $R^2 = 0.3345$ | `0.5783194125767247`, `0.33445334296308793` | `design_notes.gbdt_covariate_corr_with_y`, `gbdt_covariate_r2` |
| Single-variance MC relative SE `10.03%`; paired delta-method VarRed SE `3.62–3.85 pp` | `sqrt(2 / (200 - 1)) = 0.100251`; `100*sqrt(2*r^2*(1-r)/199)` | Computed from `run_metadata.n_reps` & `variance_ratio_vs_diff` |
| **$n=50,000$ Diff-in-Means:** mean `0.010493`, SD `0.001783`, var_red `0.00%`, cov `0.945`, A/A FPR `0.050` | `0.0104932`, `0.001783430650297934`, `0.0`, `0.945`, `0.05` | `simulation.by_sample_size."50000".ab_test/aa_test.diff_in_means` |
| **$n=50,000$ Linear CUPED:** mean `0.008079`, SD `0.001586`, var_red `20.88%`, cov `0.705`, A/A FPR `0.055` | `0.008079028860531084`, `0.0015863279019111846`, `20.88233275458533`, `0.705`, `0.055` | `simulation.by_sample_size."50000".ab_test/aa_test.linear_cuped` |
| **$n=50,000$ Lin (2013):** mean `0.007467`, SD `0.001569`, var_red `22.56%`, cov `0.555`, A/A FPR `0.055` | `0.007467381609642648`, `0.001569457815879009`, `22.55616662348888`, `0.555`, `0.055` | `simulation.by_sample_size."50000".ab_test/aa_test.lin_regression` |
| **$n=50,000$ GBDT-CUPED:** mean `0.006531`, SD `0.001513`, var_red `28.05%`, cov `0.295`, A/A FPR `0.035` | `0.0065312647343749594`, `0.0015127348203183906`, `28.052922939402592`, `0.295`, `0.035` | `simulation.by_sample_size."50000".ab_test/aa_test.gbdt_cuped` |
| **$n=200,000$ Diff-in-Means:** mean `0.010325`, SD `0.000863`, var_red `0.00%`, cov `0.960`, A/A FPR `0.040` | `0.0103246`, `0.0008631907852023743`, `0.0`, `0.96`, `0.04` | `simulation.by_sample_size."200000".ab_test/aa_test.diff_in_means` |
| **$n=200,000$ Linear CUPED:** mean `0.007952`, SD `0.000765`, var_red `21.54%`, cov `0.135`, A/A FPR `0.045` | `0.007952093277465344`, `0.0007645981273174163`, `21.539175239301557`, `0.135`, `0.045` | `simulation.by_sample_size."200000".ab_test/aa_test.linear_cuped` |
| **$n=200,000$ Lin (2013):** mean `0.007365`, SD `0.000741`, var_red `26.30%`, cov `0.040`, A/A FPR `0.035` | `0.007364988343210255`, `0.000741060049393006`, `26.295634619912345`, `0.04`, `0.035` | `simulation.by_sample_size."200000".ab_test/aa_test.lin_regression` |
| **$n=200,000$ GBDT-CUPED:** mean `0.006441`, SD `0.000715`, var_red `31.33%`, cov `0.000`, A/A FPR `0.040` | `0.006441343215050601`, `0.0007153162107780168`, `31.327549712394244`, `0.0`, `0.04` | `simulation.by_sample_size."200000".ab_test/aa_test.gbdt_cuped` |

## 9. DoWhy Identification & Refutations (`results/dowhy_refutation.json`)

| Reported Value | Exact JSON Value | Source Key Path (`dowhy_refutation.json -> ...`) |
| :--- | :--- | :--- |
| Sample `1,000,000` rows, `30` sims, `subset_fraction = 0.8`, runtime `116.03 s` (`1.93 min`) | `1000000`, `30`, `0.8`, `116.026` | `run_metadata.sample_rows`, `num_simulations`, `subset_fraction`, `total_runtime_s` |
| Unadjusted Diff-in-Means `0.010344` | `0.01034352941176471` | `diff_in_means_ate` |
| `backdoor.linear_regression` `0.006776` | `0.006776073356683662` | `estimates."backdoor.linear_regression".ate_estimate` |
| `backdoor.propensity_score_weighting` `0.007752` | `0.007751688458932766` | `estimates."backdoor.propensity_score_weighting".ate_estimate` |
| `placebo_treatment_refuter`: `-0.000026`, `0.39%` of original magnitude (`100.39%` sign-crossing shift), `p = 0.4817` | `-2.6486011971758176e-05`, `100.3908755200478`, `0.48165699357113734` | `refutations.placebo_treatment_refuter.*` |
| `random_common_cause`: `0.006776`, `0.002%` shift, `p = 0.3703` | `0.006775960195265904`, `0.0016700146500979683`, `0.37027139128997133` | `refutations.random_common_cause.*` |
| `data_subset_refuter`: `0.006850`, `1.096%` shift, `p = 0.3696` | `0.006850360630395915`, `1.0963174363952022`, `0.36959565339091405` | `refutations.data_subset_refuter.*` |

## 10. Policy Simulation (`results/policy_simulation.json`)

| Reported Value | Exact JSON Value | Source Key Path (`policy_simulation.json -> by_score_source.<src> -> ...`) |
| :--- | :--- | :--- |
| Assumed `$50.00`/conv, `$0.05`/contact, ratio `1000.0`, runtime `28.32 s` (`0.47 min`) | `50.0`, `0.05`, `1000.0`, `28.317` | `run_metadata.value_per_conversion`, `cost_per_contact`, `total_runtime_s` |
| `visit` **Random** 10%: `$14,702.28` `[1,380, 29,181]`, `15,014.7` visit; 20%: `$28,228.35` `[9,256, 49,559]`, `3,360.5` conv (`20.9%`), `28,208.9` visit; 100%: `$106,156.17` (`15.19%` ROI), `16,102.7` conv, `144,582.6` visit | `14702.2761`, `15014.6634`, `28228.3525`, `3360.4855`, `28208.8659`, `106156.1652`, `15.1873`, `16102.7153`, `144582.5760` | `visit.policies.random.frontier`, `bootstrap_cis_by_budget_pct`, `optimal_budget` |
| `visit` **Propensity** 10%: `$497,545.23` `[459,112, 551,845]`, `11,348.9` conv, `71,537.1` visit; 20%: `$556,683.03` `[516,017, 607,898]`, `398.21%` ROI, `13,929.6` conv (`86.5%`), `106,676.9` visit | `497545.2345`, `11348.8639`, `71537.1412`, `556683.0269`, `398.2112`, `13929.5789`, `106676.9466` | `visit.policies.propensity.*` |
| `visit` **S-Learner** 10%: `$464,416.87` `[426,254, 504,842]`, `10,686.3` conv, `87,226.2` visit; 20%: `$528,229.19` `[482,280, 570,765]`, `377.86%` ROI, `13,360.5` conv (`83.0%`), `108,440.2` visit | `464416.8705`, `10686.30`, `87226.20`, `528229.1879`, `377.8574`, `13360.5022`, `108440.1508` | `visit.policies.s_learner.*` |
| `visit` **X-Learner** 10%: `$447,899.81` `[412,937, 483,797]`; 20%: `$504,360.35` `[465,888, 546,423]`, `360.78%` ROI, `12,883.1` conv (`80.0%`), `110,564.0` visit | `447899.81`, `504360.3498`, `360.7833`, `12883.1254`, `110563.9611` | `visit.policies.x_learner.*` |
| `visit` **T-Learner** 10%: `$435,888.81` `[395,036, 473,624]`; 20%: `$479,808.51` `[441,359, 521,518]`, `343.22%` ROI, `12,392.1` conv (`77.0%`), `109,554.1` visit | `435888.81`, `479808.5111`, `343.2207`, `12392.0886`, `109554.1020` | `visit.policies.t_learner.*` |
| `conversion` **Random** 10%: `$-41.65` `[-14,388, 15,981]`; 20%: `$122.08` `[-19,212, 19,196]`, `2,798.4` conv (`17.4%`), `26,335.8` visit; 85%: `$118,367.41` (`19.92%` ROI) | `-41.65`, `122.08`, `2798.36`, `26335.82`, `118367.4085`, `19.9227` | `conversion.policies.random.*` |
| `conversion` **Propensity** 10%: `$510,638.82` `[469,922, 552,597]`; 20%: `$552,015.68` `[510,620, 597,229]`, `394.87%` ROI, `13,836.2` conv (`85.9%`), `106,544.3` visit | `510638.82`, `552015.6772`, `394.8725`, `13836.2319`, `106544.3388` | `conversion.policies.propensity.*` |
| `conversion` **S-Learner** 10%: `$490,729.91` `[451,471, 532,212]`; 20%: `$540,953.86` `[500,809, 580,079]`, `386.96%` ROI, `13,615.0` conv (`84.6%`), `110,983.7` visit | `490729.91`, `540953.8636`, `386.9597`, `13614.9957`, `110983.7292` | `conversion.policies.s_learner.*` |
| `conversion` **X-Learner** 10%: `$470,249.10` `[425,961, 515,107]`; 20%: `$501,716.39` `[458,380, 540,700]`, `358.89%` ROI, `12,830.2` conv (`79.7%`), `101,227.0` visit | `470249.10`, `501716.3890`, `358.8920`, `12830.2462`, `101227.0484` | `conversion.policies.x_learner.*` |
| `conversion` **T-Learner** 10%: `$439,855.17` `[410,089, 481,208]`; 20%: `$457,647.89` `[426,087, 495,881]`, `11,948.9` conv (`74.2%`), `99,882.0` visit; 15%: `$458,083.63` (`436.91%` ROI) | `439855.17`, `457647.89`, `11948.88`, `99882.03`, `458083.6279`, `436.9070` | `conversion.policies.t_learner.*` |
| `visit` sensitivity `200:1`: Random `-$26,368.89`, Propensity `$52,586.35`, S-Learner `$40,693.63`, diff `-$11,892.72`; `5000:1`: Propensity `50%` (`$3,550,840.37`), S-Learner `50%` (`$3,481,782.07`), T/X/Random `100%` (`$3,326,699.23`, `475.94%` ROI), diff `-$69,058.30` | `-26368.89`, `52586.35`, `40693.63`, `-11892.72`, `3550840.37`, `3481782.07`, `3326699.23`, `-69058.30` | `visit.sensitivity_grid[0]`, `sensitivity_grid[4]` |
| `conversion` sensitivity `200:1`: Random `-$27,736.55`, Propensity `$56,987.95`, S-Learner `$52,375.96`, diff `-$4,611.99`; `5000:1`: Propensity `45%` (`$3,544,162.13`), S-Learner `50%` (`$3,488,668.57`), T/X/Random `100%` (`$3,326,699.23`), diff `-$55,493.56` | `-27736.55`, `56987.95`, `52375.96`, `-4611.99`, `3544162.13`, `3488668.57`, `3326699.23`, `-55493.56` | `conversion.sensitivity_grid[0]`, `sensitivity_grid[4]` |
