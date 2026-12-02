"""Thirteen benchmark learners with training-partition preprocessing and tuning.

The public estimator always accepts and returns physical-unit arrays. Neither
scaling nor hyperparameter selection has access to the scored outer partition.
Optional learner packages are imported only when their learner is requested.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np
from joblib import parallel_config
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import MultiTaskElasticNet, MultiTaskLasso
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .parallel import effective_workers, is_serial_execution, is_worker, parallel_map, serial_execution


MODEL_LABELS = {
    "xgboost_regressor": "XGBoost",
    "lightgbm_regressor": "LightGBM",
    "catboost_regressor": "CatBoost",
    "adaboost_regressor": "AdaBoost",
    "random_forest_regressor": "Random Forest",
    "extra_trees_regressor": "Extra Trees",
    "svr_regressor": "SVR",
    "knn_regressor": "k-NN",
    "pls_regressor": "PLS",
    "multitask_elastic_net_regressor": "Multi-task Elastic Net",
    "multitask_lasso_regressor": "Multi-task Lasso",
    "ann_deep_regressor": "MLP",
    "tabnet_regressor": "TabNet",
}
MODEL_NAMES = tuple(MODEL_LABELS)
_SCALAR_OUTPUT_MODELS = frozenset({
    "xgboost_regressor", "lightgbm_regressor", "catboost_regressor", "adaboost_regressor", "svr_regressor",
})


def _array(values: Any, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite two-dimensional array.")
    return result


def _predict_catboost_output(task: tuple[Any, np.ndarray, int]) -> np.ndarray:
    estimator, features, threads = task
    return np.asarray(estimator.predict(features, thread_count=threads), dtype=np.float64)


class TabNetAdapter(RegressorMixin, BaseEstimator):
    """Cloneable adapter for the actual attentive TabNet regression network.

    No validation set is consumed: the configured epoch budget is used in full.
    Internal tensors are float32; returned physical-unit predictions are float64.
    """

    def __init__(self, params: Mapping[str, Any]):
        self.params = params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabNetAdapter":
        import torch
        from pytorch_tabnet.tab_model import TabNetRegressor

        features = _array(X, "X")
        targets = _array(y, "y")
        if len(features) != len(targets) or len(features) < 2:
            raise ValueError("TabNet requires at least two paired training rows.")
        params = deepcopy(dict(self.params))
        width = int(params.pop("width"))
        learning_rate = float(params.pop("learning_rate"))
        epochs = int(params.pop("max_epochs"))
        batch_size = int(params.pop("batch_size"))
        virtual_batch_size = int(params.pop("virtual_batch_size"))
        num_workers = int(params.pop("num_workers", 0))
        deterministic = bool(params.pop("deterministic", True))
        torch_threads = params.pop("torch_threads", None)
        if epochs < 1 or batch_size < 2 or virtual_batch_size < 2:
            raise ValueError("TabNet epochs must be positive and batch sizes at least two.")
        previous_threads = torch.get_num_threads()
        if torch_threads is not None:
            torch.set_num_threads(int(torch_threads))
        torch.manual_seed(int(params["seed"]))
        # BatchNorm fails on a singleton final batch; retain every training row by
        # lowering the batch size, rather than dropping observations silently.
        batch_size = min(batch_size, len(features))
        while batch_size > 2 and len(features) % batch_size == 1:
            batch_size -= 1
        if len(features) % batch_size == 1:
            batch_size = len(features)
        # Ghost BatchNorm splits each physical batch into ceil(B/v) chunks.
        # At v>=3 every possible remainder B>=2 has chunks of at least two;
        # at v=2 an odd remainder would create a forbidden singleton chunk.
        virtual_batch_size = min(max(virtual_batch_size, 3), batch_size)
        self.resolved_batch_size_ = batch_size
        self.resolved_virtual_batch_size_ = virtual_batch_size
        previous_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(deterministic)
            self.model_ = TabNetRegressor(
                n_d=width, n_a=width, optimizer_fn=torch.optim.Adam,
                optimizer_params={"lr": learning_rate}, **params,
            )
            self.model_.fit(
                features.astype(np.float32), targets.astype(np.float32),
                max_epochs=epochs, patience=0, batch_size=batch_size,
                virtual_batch_size=virtual_batch_size, num_workers=num_workers,
                drop_last=False, pin_memory=False, compute_importance=False,
            )
        finally:
            torch.use_deterministic_algorithms(previous_deterministic)
            if torch_threads is not None:
                torch.set_num_threads(previous_threads)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "model_")
        import torch

        previous_threads = torch.get_num_threads()
        threads = 1 if is_serial_execution() or is_worker() else self.params.get("torch_threads", 1)
        try:
            torch.set_num_threads(int(threads))
            return np.asarray(self.model_.predict(_array(X, "X").astype(np.float32)), dtype=np.float64)
        finally:
            torch.set_num_threads(previous_threads)


def _native_estimator(name: str, params: Mapping[str, Any], seed: int, n_jobs: int,
                      estimator_threads: int = 1) -> Any:
    resolved = deepcopy(dict(params))
    if name not in MODEL_LABELS:
        raise ValueError(f"Unknown baseline {name!r}; expected one of {MODEL_NAMES}.")
    if name == "xgboost_regressor":
        from xgboost import XGBRegressor

        resolved["random_state"] = seed
        resolved["n_jobs"] = estimator_threads
        return MultiOutputRegressor(XGBRegressor(**resolved), n_jobs=n_jobs)
    if name == "lightgbm_regressor":
        from lightgbm import LGBMRegressor

        resolved["random_state"] = seed
        resolved["n_jobs"] = estimator_threads
        return MultiOutputRegressor(LGBMRegressor(**resolved), n_jobs=n_jobs)
    if name == "catboost_regressor":
        from catboost import CatBoostRegressor

        resolved["random_seed"] = seed
        resolved["thread_count"] = estimator_threads
        return MultiOutputRegressor(CatBoostRegressor(**resolved), n_jobs=n_jobs)
    if name == "adaboost_regressor":
        tree_params = resolved.pop("base_estimator", None)
        if tree_params is not None:
            if "estimator" in resolved:
                raise ValueError("Specify only one AdaBoost base estimator.")
            resolved["estimator"] = DecisionTreeRegressor(random_state=seed, **tree_params)
        resolved["random_state"] = seed
        return MultiOutputRegressor(AdaBoostRegressor(**resolved), n_jobs=n_jobs)
    if name == "svr_regressor":
        return MultiOutputRegressor(SVR(**resolved), n_jobs=n_jobs)
    factories = {
        "random_forest_regressor": RandomForestRegressor,
        "extra_trees_regressor": ExtraTreesRegressor,
        "knn_regressor": KNeighborsRegressor,
        "pls_regressor": PLSRegression,
        "multitask_elastic_net_regressor": MultiTaskElasticNet,
        "multitask_lasso_regressor": MultiTaskLasso,
        "ann_deep_regressor": MLPRegressor,
    }
    if name == "tabnet_regressor":
        # Fail on missing packages before launching a search, rather than
        # recording every trial as an apparent hyperparameter failure.
        import torch  # noqa: F401
        from pytorch_tabnet import tab_model  # noqa: F401

        resolved["seed"] = seed
        resolved["torch_threads"] = estimator_threads
        if is_worker() or is_serial_execution():
            resolved["num_workers"] = 0
        return TabNetAdapter(resolved)
    if name in {"random_forest_regressor", "extra_trees_regressor", "knn_regressor"}:
        resolved["n_jobs"] = estimator_threads
    if name not in {"knn_regressor", "pls_regressor"}:
        resolved["random_state"] = seed
    if name == "ann_deep_regressor" and isinstance(resolved.get("hidden_layer_sizes"), list):
        resolved["hidden_layer_sizes"] = tuple(resolved["hidden_layer_sizes"])
    return factories[name](**resolved)


class BaselineRegressor(RegressorMixin, BaseEstimator):
    """Physical-unit multiresponse learner with fold-local scalers."""

    def __init__(self, name: str, settings: Mapping[str, Any], seed: int,
                 overrides: Mapping[str, Any] | None = None, n_jobs: int = 1,
                 estimator_threads: int = 1):
        self.name = name
        self.settings = settings
        self.seed = seed
        self.overrides = overrides
        self.n_jobs = n_jobs
        self.estimator_threads = estimator_threads

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineRegressor":
        started = perf_counter()
        features = _array(X, "X")
        targets = _array(y, "y")
        if len(features) != len(targets):
            raise ValueError("X and y must have matching row counts.")
        if (isinstance(self.estimator_threads, bool) or not isinstance(self.estimator_threads, Integral)
                or self.estimator_threads < 1):
            raise ValueError("estimator_threads must be a positive integer.")
        requested_output_workers = effective_workers(self.n_jobs, targets.shape[1])
        output_workers = requested_output_workers if self.name in _SCALAR_OUTPUT_MODELS else 1
        self.estimator_threads_ = (1 if is_worker() or is_serial_execution() or output_workers > 1
                                   else int(self.estimator_threads))
        flags = self.settings.get("hyperparameters", self.settings)
        self.feature_scaler_ = StandardScaler().fit(features) if flags["scale_features"] else None
        self.target_scaler_ = StandardScaler().fit(targets) if flags["scale_targets"] else None
        transformed_X = self.feature_scaler_.transform(features) if self.feature_scaler_ is not None else features
        transformed_y = self.target_scaler_.transform(targets) if self.target_scaler_ is not None else targets
        params = dict(self.settings["training_defaults"])
        params.update(self.overrides or {})
        self.estimator_ = _native_estimator(self.name, params, int(self.seed), output_workers,
                                           self.estimator_threads_)
        if self.name in {"multitask_elastic_net_regressor", "multitask_lasso_regressor"}:
            transformed_X, transformed_y = np.asfortranarray(transformed_X), np.asfortranarray(transformed_y)
        # MultiOutputRegressor's jobs are processes, each with one native thread.
        # This bounds 161 independent output fits without multiplying BLAS/OpenMP
        # pools by the number of outputs. Enclosing fold/model workers stay serial.
        output_context = (parallel_config(backend="loky", inner_max_num_threads=self.estimator_threads_)
                          if isinstance(self.estimator_, MultiOutputRegressor) else nullcontext())
        with threadpool_limits(limits=self.estimator_threads_), output_context:
            self.estimator_.fit(transformed_X, transformed_y)
        self.n_features_in_ = features.shape[1]
        self.n_outputs_ = targets.shape[1]
        self.training_feature_sd_ = np.std(features, axis=0, ddof=0)
        self.training_target_sd_ = np.std(targets, axis=0, ddof=0)
        # Preparation time includes validation, training-only preprocessing and
        # the final fit. It excludes all hyperparameter-search fits.
        self.fit_seconds_ = perf_counter() - started
        return self

    @contextmanager
    def single_thread_prediction(self):
        """Temporarily reproduce the single-worker prediction timing contract."""
        check_is_fitted(self, "estimator_")
        estimators = [self.estimator_]
        if isinstance(self.estimator_, MultiOutputRegressor):
            estimators.extend(self.estimator_.estimators_)
        previous_jobs = [(estimator, estimator.n_jobs) for estimator in estimators
                         if hasattr(estimator, "n_jobs")]
        previous_threads = self.estimator_threads_
        try:
            self.estimator_threads_ = 1
            for estimator, _ in previous_jobs:
                estimator.set_params(n_jobs=1)
            with serial_execution(), threadpool_limits(limits=1):
                yield self
        finally:
            for estimator, jobs in previous_jobs:
                estimator.set_params(n_jobs=jobs)
            self.estimator_threads_ = previous_threads

    def linear_coefficients(self) -> dict[str, np.ndarray]:
        """Inspect PLS/multi-task linear maps in physical and standardized units.

        Every coefficient matrix is [input, output]. Physical coefficients and
        intercept exactly reconstruct ``predict``; standardized coefficients
        use population SDs of the rows passed to this final fit. Neural-network
        layers and nonlinear ensembles do not expose one such global linear map.
        """
        check_is_fitted(self, "estimator_")
        if self.name not in {"pls_regressor", "multitask_elastic_net_regressor", "multitask_lasso_regressor"}:
            raise ValueError(f"{self.name} does not define a global linear coefficient map.")
        native = np.asarray(self.estimator_.coef_, dtype=np.float64)
        if native.shape != (self.n_outputs_, self.n_features_in_):
            raise RuntimeError(f"Unexpected native coefficient shape: {native.shape}.")
        coefficients = native.T
        native_intercept = np.atleast_1d(np.asarray(self.estimator_.intercept_, dtype=float))
        if self.name == "pls_regressor":
            # sklearn PLS centers its supplied input even when scale=False.
            native_intercept = native_intercept - self.estimator_._x_mean @ coefficients
        x_mean = self.feature_scaler_.mean_ if self.feature_scaler_ is not None else np.zeros(self.n_features_in_)
        x_scale = self.feature_scaler_.scale_ if self.feature_scaler_ is not None else np.ones(self.n_features_in_)
        y_mean = self.target_scaler_.mean_ if self.target_scaler_ is not None else np.zeros(self.n_outputs_)
        y_scale = self.target_scaler_.scale_ if self.target_scaler_ is not None else np.ones(self.n_outputs_)
        physical = coefficients * y_scale[None, :] / x_scale[:, None]
        intercept = y_mean + native_intercept * y_scale - x_mean @ physical
        standardized = np.full_like(physical, np.nan)
        varying = self.training_target_sd_ > 0
        standardized[:, varying] = (physical[:, varying] * self.training_feature_sd_[:, None]
                                    / self.training_target_sd_[None, varying])
        return {"physical_coefficients": physical, "physical_intercept": intercept,
                "standardized_coefficients": standardized,
                "training_feature_SD": self.training_feature_sd_, "training_target_SD": self.training_target_sd_}

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        features = _array(X, "X")
        if features.shape[1] != self.n_features_in_:
            raise ValueError("Prediction feature count does not match the fitted learner.")
        if self.feature_scaler_ is not None:
            features = self.feature_scaler_.transform(features)
        # The timing context also applies to estimators fitted outside the
        # workflow, where output or native prediction workers may be enabled.
        force_single = is_serial_execution() or is_worker()
        if force_single and self.estimator_threads_ != 1:
            with self.single_thread_prediction():
                return self.predict(X)
        prediction_jobs = getattr(self.estimator_, "n_jobs", 1)
        if force_single and prediction_jobs != 1:
            with self.single_thread_prediction():
                return self.predict(X)
        output_context = (parallel_config(backend="loky", inner_max_num_threads=self.estimator_threads_)
                          if isinstance(self.estimator_, MultiOutputRegressor) else nullcontext())
        with threadpool_limits(limits=self.estimator_threads_), output_context:
            if self.name == "catboost_regressor":
                # CatBoost.predict defaults to all cores independently of its
                # fit thread_count, so pass the cap explicitly for every output.
                predictions = np.column_stack(parallel_map(
                    _predict_catboost_output,
                    [(estimator, features, self.estimator_threads_)
                     for estimator in self.estimator_.estimators_],
                    workers=prediction_jobs, native_threads=self.estimator_threads_,
                    desc="CatBoost outputs",
                ))
            else:
                predictions = np.asarray(self.estimator_.predict(features), dtype=np.float64)
        if predictions.ndim == 1:
            predictions = predictions[:, None]
        if self.target_scaler_ is not None:
            predictions = self.target_scaler_.inverse_transform(predictions)
        if predictions.shape != (len(features), self.n_outputs_) or not np.all(np.isfinite(predictions)):
            raise RuntimeError(f"{self.name} produced invalid predictions.")
        return predictions


def build_estimator(name: str, settings: Mapping[str, Any], seed: int,
                    overrides: Mapping[str, Any] | None = None, *, n_jobs: int = 1,
                    estimator_threads: int = 1) -> BaselineRegressor:
    """Construct an unfitted estimator; configuration defines every model parameter."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown baseline {name!r}.")
    return BaselineRegressor(name, settings, seed, overrides=overrides, n_jobs=n_jobs,
                             estimator_threads=estimator_threads)


@dataclass
class TuningResult:
    estimator: BaselineRegressor
    best_params: dict[str, Any]
    trials: list[dict[str, Any]]
    search_seconds: float
    best_score: float | None


@dataclass
class _InnerFoldTask:
    name: str
    settings: Mapping[str, Any]
    features: np.ndarray
    targets: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    scales: np.ndarray
    seed: int
    overrides: Mapping[str, Any]
    output_workers: int
    estimator_threads: int


def _score_inner_fold(task: _InnerFoldTask) -> float:
    fitted = build_estimator(
        task.name, task.settings, task.seed, task.overrides,
        n_jobs=task.output_workers, estimator_threads=task.estimator_threads,
    ).fit(task.features[task.train], task.targets[task.train])
    residuals = (fitted.predict(task.features[task.validation]) - task.targets[task.validation]) / task.scales
    return float(np.mean(residuals ** 2))


def sample_parameters(trial: Any, search_space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Sample the declarative int/float/categorical search domains from configuration."""
    result = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "categorical":
            result[name] = trial.suggest_categorical(name, spec["choices"])
        elif kind == "int":
            result[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False)))
        elif kind == "float":
            result[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))
        else:
            raise ValueError(f"Unknown search-space type {kind!r} for {name}.")
    return result


def tune_estimator(name: str, settings: Mapping[str, Any], X: np.ndarray, y: np.ndarray,
                   *, cv: int | Sequence[tuple[np.ndarray, np.ndarray]], n_trials: int,
                   seed: int, scale_floor: float = 0.0, n_jobs: int = 1,
                   estimator_threads: int = 1, inner_workers: int = 1) -> TuningResult:
    """Tune inner-fold nMSE and refit on the supplied training partition only.

    Every inner score uses population target SDs from its own inner training set.
    A component SD at or below ``scale_floor`` invalidates this comparison. With
    zero trials the configured defaults are fitted and no selection is claimed.
    Adaptive TPE trials remain sequential. Independent folds of one fixed trial
    run in processes and their scores are reduced in the original fold order,
    preserving both the objective and seeded proposal history. ``n_jobs`` sets
    output workers; ``estimator_threads`` separately caps native learner threads.
    """
    features, targets = _array(X, "X"), _array(y, "y")
    if len(features) != len(targets) or n_trials < 0 or scale_floor < 0:
        raise ValueError("Invalid tuning row counts, budget, or scale tolerance.")
    if (isinstance(estimator_threads, bool) or not isinstance(estimator_threads, Integral)
            or estimator_threads < 1):
        raise ValueError("estimator_threads must be a positive integer.")
    output_workers = effective_workers(n_jobs, targets.shape[1])
    _native_estimator(name, settings["training_defaults"], seed, output_workers, int(estimator_threads))
    folds = list(KFold(n_splits=cv, shuffle=True, random_state=seed).split(features)) if isinstance(cv, int) else list(cv)
    if not folds:
        raise ValueError("At least one inner fold is required.")
    fold_workers = effective_workers(inner_workers, len(folds))
    validated_folds = []
    for train, validation in folds:
        train, validation = np.asarray(train), np.asarray(validation)
        if train.ndim != 1 or validation.ndim != 1 or not train.size or not validation.size:
            raise ValueError("Inner fold indices must be nonempty vectors.")
        if not np.issubdtype(train.dtype, np.integer) or not np.issubdtype(validation.dtype, np.integer):
            raise ValueError("Inner fold indices must be integers.")
        if np.intersect1d(train, validation).size or min(train.min(), validation.min()) < 0 or max(train.max(), validation.max()) >= len(features):
            raise ValueError("Inner training and validation indices must be disjoint and in bounds.")
        if len(np.unique(train)) != len(train) or len(np.unique(validation)) != len(validation):
            raise ValueError("Inner fold indices must not contain duplicate observations.")
        scales = np.std(targets[train], axis=0, ddof=0)
        if np.any(scales <= scale_floor):
            raise ValueError("Inner-training target SD is zero or below the configured tolerance.")
        validated_folds.append((train, validation, scales))
    best_params: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    best_score = None
    started = perf_counter()
    if n_trials:
        import optuna

        def objective(trial: Any) -> float:
            overrides = sample_parameters(trial, settings.get("search_space", {}))
            tasks = [_InnerFoldTask(
                name, settings, features, targets, train, validation, scales, seed,
                overrides, output_workers if fold_workers == 1 else 1,
                int(estimator_threads) if fold_workers == 1 else 1,
            ) for train, validation, scales in validated_folds]
            scores = parallel_map(_score_inner_fold, tasks, workers=fold_workers,
                                  native_threads=int(estimator_threads) if fold_workers == 1 else 1,
                                  desc=f"{MODEL_LABELS[name]} inner folds")
            return float(np.mean(scores))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, n_jobs=1, catch=(ValueError,))
        completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise RuntimeError(f"No valid tuning trial completed for {name}; inspect the search domain.")
        best_params = dict(study.best_params)
        best_score = float(study.best_value)
        records = [{"trial": trial.number, "state": trial.state.name, "value": trial.value,
                    "params": dict(trial.params), "seconds": trial.duration.total_seconds() if trial.duration else None}
                   for trial in study.trials]
    search_seconds = perf_counter() - started
    fitted = build_estimator(name, settings, seed, best_params, n_jobs=n_jobs,
                             estimator_threads=estimator_threads).fit(features, targets)
    return TuningResult(fitted, best_params, records, search_seconds, best_score)
