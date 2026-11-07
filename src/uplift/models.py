"""Causal uplift learners and baseline scorers with a shared fit/predict interface.

All tree-based learners share the same fixed LightGBM hyperparameters from
``configs/default.yaml`` (capped at 8 threads, no hyperparameter sweeps) so comparisons
isolate estimator structure rather than tuning effort.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Self

import lightgbm as lgb
import numpy as np
from econml.dml import CausalForestDML
from sklearn.dummy import DummyClassifier

from uplift.data import validate_feature_columns

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 1000,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_jobs": 8,
    "random_state": 42,
    "verbose": -1,
}


def resolve_lightgbm_params(
    lgb_params: Mapping[str, Any] | None = None,
    *,
    seed: int | None = None,
    max_threads: int = 8,
) -> dict[str, Any]:
    """Normalize LightGBM parameters and enforce the 8-thread compute cap.

    Maps ``num_threads`` -> ``n_jobs`` and ``bagging_freq`` -> ``subsample_freq`` to match
    LightGBM's scikit-learn wrapper without alias warnings.
    """
    params = dict(DEFAULT_LGB_PARAMS)
    if lgb_params is not None:
        params.update(dict(lgb_params))

    if "num_threads" in params:
        num_threads = params.pop("num_threads")
        if "n_jobs" not in (lgb_params or {}):
            params["n_jobs"] = num_threads
    if "bagging_freq" in params:
        bagging_freq = params.pop("bagging_freq")
        if "subsample_freq" not in (lgb_params or {}):
            params["subsample_freq"] = bagging_freq

    thread_cap = max(1, min(int(max_threads), 8))
    params["n_jobs"] = max(1, min(int(params.get("n_jobs", thread_cap)), thread_cap, 8))
    if seed is not None:
        params["random_state"] = int(seed)
    params["verbose"] = -1
    return params


def _coerce_features(X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
    """Convert a feature matrix or DataFrame to a 2D ``float32`` array with leakage checks."""
    if hasattr(X, "columns"):
        cols = list(X.columns)  # type: ignore[union-attr]
        validate_feature_columns(cols)
        if hasattr(X, "to_numpy"):
            arr = X.to_numpy()  # type: ignore[union-attr]
        else:
            arr = np.asarray(X)
    else:
        arr = np.asarray(X)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix X, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Feature matrix X must be non-empty, got shape {arr.shape}.")
    return np.asarray(arr, dtype=np.float32)


def _coerce_binary_vector(vec: np.ndarray | Sequence[int], name: str, n: int) -> np.ndarray:
    """Validate and coerce a 1D binary vector of length ``n`` to ``int8``."""
    arr = np.asarray(vec)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"{name} must be a 1D array of length {n}, got shape {arr.shape}.")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1.")
    return arr.astype(np.int8, copy=False)


class BaseUpliftModel(ABC):
    """Abstract base class for uplift estimators and targeting baselines."""

    name: str = "base"

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = int(seed)
        self.n_features_: int | None = None

    def _validate_fit_inputs(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
        *,
        require_both_arms: bool = True,
        require_both_outcomes: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_arr = _coerce_features(X)
        n, d = x_arr.shape
        t_arr = _coerce_binary_vector(t, "t", n)
        y_arr = _coerce_binary_vector(y, "y", n)

        if require_both_arms:
            n_treat = int(np.count_nonzero(t_arr))
            if n_treat == 0 or n_treat == n:
                raise ValueError("Both treatment (t=1) and control (t=0) rows are required to fit.")
        if require_both_outcomes:
            n_pos = int(np.count_nonzero(y_arr))
            if n_pos == 0 or n_pos == n:
                raise ValueError("Both outcome classes (y=0 and y=1) are required to fit.")

        self.n_features_ = d
        return x_arr, t_arr, y_arr

    def _validate_predict_inputs(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        if self.n_features_ is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before predict_uplift.")
        x_arr = _coerce_features(X)
        if x_arr.shape[1] != self.n_features_:
            raise ValueError(
                f"Feature count mismatch: fitted on {self.n_features_}, got {x_arr.shape[1]}."
            )
        return x_arr

    @abstractmethod
    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        """Fit the model on covariates ``X``, binary treatment ``t``, and binary outcome ``y``."""

    @abstractmethod
    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        """Predict per-unit uplift (targeting priority score) for covariates ``X``."""


class RandomScorer(BaseUpliftModel):
    """Uniform random targeting baseline (expected Qini and AUUC near 0.0)."""

    name: str = "random"

    def __init__(self, *, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._rng = np.random.default_rng(self.seed)

    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        self._validate_fit_inputs(X, t, y, require_both_arms=False, require_both_outcomes=False)
        self._rng = np.random.default_rng(self.seed)
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        x_arr = self._validate_predict_inputs(X)
        return self._rng.uniform(0.0, 1.0, size=x_arr.shape[0]).astype(np.float64)


class PropensityScorer(BaseUpliftModel):
    """Outcome-propensity baseline estimating ``P(y=1 | X)`` across all units.

    Ignores treatment assignment and ranks users by baseline likelihood of responding
    ("target likely converters"), which serves as the non-causal benchmark against CATE models.
    """

    name: str = "propensity"

    def __init__(
        self,
        lgb_params: Mapping[str, Any] | None = None,
        *,
        seed: int = 42,
        max_threads: int = 8,
    ) -> None:
        super().__init__(seed=seed)
        self.lgb_params = resolve_lightgbm_params(lgb_params, seed=seed, max_threads=max_threads)
        self.model_: lgb.LGBMClassifier | None = None

    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        x_arr, _, y_arr = self._validate_fit_inputs(X, t, y, require_both_arms=False)
        clf = lgb.LGBMClassifier(**self.lgb_params)
        clf.fit(x_arr, y_arr)
        self.model_ = clf
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        x_arr = self._validate_predict_inputs(X)
        if self.model_ is None:
            raise RuntimeError("PropensityScorer is not fitted.")
        return self.model_.predict_proba(x_arr)[:, 1].astype(np.float64, copy=False)


class SLearner(BaseUpliftModel):
    """Single-model S-learner estimating ``P(y=1 | X, T=1) - P(y=1 | X, T=0)``."""

    name: str = "s_learner"

    def __init__(
        self,
        lgb_params: Mapping[str, Any] | None = None,
        *,
        seed: int = 42,
        max_threads: int = 8,
    ) -> None:
        super().__init__(seed=seed)
        self.lgb_params = resolve_lightgbm_params(lgb_params, seed=seed, max_threads=max_threads)
        self.model_: lgb.LGBMClassifier | None = None

    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        x_arr, t_arr, y_arr = self._validate_fit_inputs(X, t, y)
        n, d = x_arr.shape
        x_aug = np.empty((n, d + 1), dtype=np.float32)
        x_aug[:, :-1] = x_arr
        x_aug[:, -1] = t_arr.astype(np.float32, copy=False)

        clf = lgb.LGBMClassifier(**self.lgb_params)
        clf.fit(x_aug, y_arr)
        self.model_ = clf
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        x_arr = self._validate_predict_inputs(X)
        if self.model_ is None:
            raise RuntimeError("SLearner is not fitted.")
        n, d = x_arr.shape
        x_buf = np.empty((n, d + 1), dtype=np.float32)
        x_buf[:, :-1] = x_arr

        x_buf[:, -1] = 1.0
        p1 = self.model_.predict_proba(x_buf)[:, 1].astype(np.float64, copy=False)
        x_buf[:, -1] = 0.0
        p0 = self.model_.predict_proba(x_buf)[:, 1].astype(np.float64, copy=False)
        return p1 - p0


class TLearner(BaseUpliftModel):
    """Two-model T-learner fitting separate outcome classifiers on treated and control arms."""

    name: str = "t_learner"

    def __init__(
        self,
        lgb_params: Mapping[str, Any] | None = None,
        *,
        seed: int = 42,
        max_threads: int = 8,
    ) -> None:
        super().__init__(seed=seed)
        self.lgb_params = resolve_lightgbm_params(lgb_params, seed=seed, max_threads=max_threads)
        self.model_treat_: lgb.LGBMClassifier | None = None
        self.model_ctrl_: lgb.LGBMClassifier | None = None

    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        x_arr, t_arr, y_arr = self._validate_fit_inputs(X, t, y)
        treat_mask = t_arr == 1
        ctrl_mask = ~treat_mask

        clf_t = lgb.LGBMClassifier(**self.lgb_params)
        clf_t.fit(x_arr[treat_mask], y_arr[treat_mask])

        clf_c = lgb.LGBMClassifier(**self.lgb_params)
        clf_c.fit(x_arr[ctrl_mask], y_arr[ctrl_mask])

        self.model_treat_ = clf_t
        self.model_ctrl_ = clf_c
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        x_arr = self._validate_predict_inputs(X)
        if self.model_treat_ is None or self.model_ctrl_ is None:
            raise RuntimeError("TLearner is not fitted.")
        p1 = self.model_treat_.predict_proba(x_arr)[:, 1].astype(np.float64, copy=False)
        p0 = self.model_ctrl_.predict_proba(x_arr)[:, 1].astype(np.float64, copy=False)
        return p1 - p0


class XLearner(BaseUpliftModel):
    """Künzel et al. (2019) X-learner with constant design propensity weighting.

    Stage 1 fits separate response models ``mu_1(x)`` (treated) and ``mu_0(x)`` (control).
    Imputed individual treatment effects are constructed cross-arm:
    ``D_1 = Y^1 - mu_0(X^1)`` on treated units and ``D_0 = mu_1(X^0) - Y^0`` on control
    units. Stage 2 fits LightGBM regressors ``tau_1(x)`` and ``tau_0(x)`` on these imputed
    effects and combines them via ``tau(x) = e(x) * tau_0(x) + (1 - e(x)) * tau_1(x)``.

    Why constant empirical propensity ``e(x) = mean(t)``:
    Across Criteo Uplift v2.1, SMD < 0.1 on all features while propensity AUC 0.5097 indicates
    a small imbalance; a constant ``e(x) = mean(t)`` (~0.85) is used as the design propensity
    for Stage-2 combination. Using the constant empirical treatment share avoids injecting
    noisy propensity-model variance into the weighting while still giving 0.85 weight to
    ``tau_0`` (which uses the high-sample treated outcome model ``mu_1`` to impute control
    counterfactuals) and 0.15 weight to ``tau_1``, directly addressing the 85/15 arm imbalance.
    """

    name: str = "x_learner"

    def __init__(
        self,
        lgb_params: Mapping[str, Any] | None = None,
        *,
        propensity: float | None = None,
        seed: int = 42,
        max_threads: int = 8,
    ) -> None:
        super().__init__(seed=seed)
        if propensity is not None and not (0.0 < propensity < 1.0):
            raise ValueError(f"propensity must lie strictly in (0, 1), got {propensity}.")
        self.propensity = float(propensity) if propensity is not None else None
        self.lgb_params = resolve_lightgbm_params(lgb_params, seed=seed, max_threads=max_threads)
        self.mu_treat_: lgb.LGBMClassifier | None = None
        self.mu_ctrl_: lgb.LGBMClassifier | None = None
        self.tau_treat_: lgb.LGBMRegressor | None = None
        self.tau_ctrl_: lgb.LGBMRegressor | None = None
        self.empirical_propensity_: float | None = None

    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        x_arr, t_arr, y_arr = self._validate_fit_inputs(X, t, y)
        treat_mask = t_arr == 1
        ctrl_mask = ~treat_mask

        x_treat = x_arr[treat_mask]
        x_ctrl = x_arr[ctrl_mask]
        y_treat = y_arr[treat_mask]
        y_ctrl = y_arr[ctrl_mask]

        # Stage 1: response surface models on each arm.
        mu_1 = lgb.LGBMClassifier(**self.lgb_params)
        mu_1.fit(x_treat, y_treat)
        mu_0 = lgb.LGBMClassifier(**self.lgb_params)
        mu_0.fit(x_ctrl, y_ctrl)

        # Cross-arm imputed treatment effects (out-of-sample wrt Stage 1 models).
        d_1 = y_treat.astype(np.float64) - mu_0.predict_proba(x_treat)[:, 1]
        d_0 = mu_1.predict_proba(x_ctrl)[:, 1] - y_ctrl.astype(np.float64)

        # Stage 2: regress imputed effects onto covariates using matching tree complexity.
        reg_params = dict(self.lgb_params)
        reg_params["objective"] = "regression"

        tau_1 = lgb.LGBMRegressor(**reg_params)
        tau_1.fit(x_treat, d_1)

        tau_0 = lgb.LGBMRegressor(**reg_params)
        tau_0.fit(x_ctrl, d_0)

        self.mu_treat_ = mu_1
        self.mu_ctrl_ = mu_0
        self.tau_treat_ = tau_1
        self.tau_ctrl_ = tau_0
        self.empirical_propensity_ = (
            self.propensity if self.propensity is not None else float(np.mean(t_arr))
        )
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        x_arr = self._validate_predict_inputs(X)
        if self.tau_treat_ is None or self.tau_ctrl_ is None or self.empirical_propensity_ is None:
            raise RuntimeError("XLearner is not fitted.")
        tau_0_pred = self.tau_ctrl_.predict(x_arr).astype(np.float64, copy=False)
        tau_1_pred = self.tau_treat_.predict(x_arr).astype(np.float64, copy=False)
        e = self.empirical_propensity_
        return e * tau_0_pred + (1.0 - e) * tau_1_pred


class CausalForestModel(BaseUpliftModel):
    """Wrapper around ``econml.dml.CausalForestDML`` with LightGBM nuisances.

    Uses cross-fitted LightGBM outcome/treatment nuisance models (or a constant
    randomized propensity baseline via ``propensity_mode="constant"``) and an
    honest causal forest for heterogeneous treatment effect estimation and
    confidence-interval inference on the ATE.
    """

    name: str = "causal_forest"

    def __init__(
        self,
        lgb_params: Mapping[str, Any] | None = None,
        *,
        n_estimators: int = 200,
        min_samples_leaf: int = 200,
        max_samples: float = 0.45,
        cv: int = 2,
        subforest_size: int = 4,
        discrete_outcome: bool = True,
        propensity_mode: str = "lightgbm",
        seed: int = 42,
        max_threads: int = 8,
    ) -> None:
        super().__init__(seed=seed)
        if propensity_mode not in ("lightgbm", "constant"):
            raise ValueError(
                f"propensity_mode must be 'lightgbm' or 'constant', got {propensity_mode!r}."
            )
        if n_estimators < 1 or n_estimators % subforest_size != 0:
            raise ValueError(
                f"n_estimators ({n_estimators}) must be >= 1 and divisible by "
                f"subforest_size ({subforest_size})."
            )
        self.max_threads = max(1, min(int(max_threads), 8))
        self.lgb_params = resolve_lightgbm_params(
            lgb_params, seed=seed, max_threads=self.max_threads
        )
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_samples = float(max_samples)
        self.cv = int(cv)
        self.subforest_size = int(subforest_size)
        self.discrete_outcome = bool(discrete_outcome)
        self.propensity_mode = propensity_mode
        self.model_: CausalForestDML | None = None
        self.empirical_propensity_: float | None = None

    def _build_nuisance_models(self) -> tuple[Any, Any]:
        if self.discrete_outcome:
            model_y: Any = lgb.LGBMClassifier(**self.lgb_params)
        else:
            reg_params = dict(self.lgb_params)
            reg_params["objective"] = "regression"
            model_y = lgb.LGBMRegressor(**reg_params)

        if self.propensity_mode == "constant":
            model_t: Any = DummyClassifier(strategy="prior")
        else:
            t_params = dict(self.lgb_params)
            t_params["n_estimators"] = min(int(t_params.get("n_estimators", 200)), 100)
            t_params["num_leaves"] = min(int(t_params.get("num_leaves", 63)), 31)
            model_t = lgb.LGBMClassifier(**t_params)
        return model_y, model_t

    def fit(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        t: np.ndarray | Sequence[int],
        y: np.ndarray | Sequence[int],
    ) -> Self:
        x_arr, t_arr, y_arr = self._validate_fit_inputs(X, t, y)
        model_y, model_t = self._build_nuisance_models()

        cf = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_outcome=self.discrete_outcome,
            discrete_treatment=True,
            cv=self.cv,
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_samples=self.max_samples,
            subforest_size=self.subforest_size,
            honest=True,
            inference=True,
            n_jobs=self.max_threads,
            random_state=self.seed,
        )
        y_fit = y_arr if self.discrete_outcome else y_arr.astype(np.float64, copy=False)
        cf.fit(y_fit, t_arr, X=x_arr)
        self.model_ = cf
        self.empirical_propensity_ = float(np.mean(t_arr))
        return self

    def predict_uplift(self, X: np.ndarray | pd.DataFrame | pl.DataFrame) -> np.ndarray:
        x_arr = self._validate_predict_inputs(X)
        if self.model_ is None:
            raise RuntimeError("CausalForestModel is not fitted.")
        return np.asarray(self.model_.effect(x_arr), dtype=np.float64).ravel()

    def ate_inference(
        self,
        X: np.ndarray | pd.DataFrame | pl.DataFrame,
        *,
        alpha: float = 0.05,
    ) -> dict[str, float]:
        """Return econml BLB-based ATE estimate, standard error, and CI on ``X``."""
        x_arr = self._validate_predict_inputs(X)
        if self.model_ is None:
            raise RuntimeError("CausalForestModel is not fitted.")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
        inf = self.model_.ate_inference(x_arr)
        ci_low, ci_high = inf.conf_int_mean(alpha=alpha)
        return {
            "ate": float(np.asarray(inf.mean_point).item()),
            "std_point": float(np.asarray(inf.std_point).item()),
            "stderr_mean": float(np.asarray(inf.stderr_mean).item()),
            "ci_low": float(np.asarray(ci_low).item()),
            "ci_high": float(np.asarray(ci_high).item()),
            "zstat": float(np.asarray(inf.zstat()).item()),
            "p_value": float(np.asarray(inf.pvalue()).item()),
            "alpha": float(alpha),
        }
