# criteo-uplift-causal-engine

Reproducible uplift-modeling pipeline on the Criteo Uplift Prediction Dataset v2.1 (13,979,592 rows). It ranks users by estimated incremental effect (S/T/X-learners, `CausalForestDML`) rather than by propensity to convert. The models sit inside an experimentation harness with randomization checks, paired bootstrap comparisons, CUPED variance reduction, DoWhy refutations and a budgeted targeting simulation.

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
