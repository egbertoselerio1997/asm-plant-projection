"""Reproducible component, physical, scarcity, extrapolation and timing diagnostics.

Outer-fold summaries are descriptive. Optional paired resampling describes case
uncertainty conditional on already fitted models, not uncertainty from retraining.
All scales are estimated from the designated training reference, never test data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Any

import numpy as np


def _matrix(values: Any, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite matrix.")
    return result


def _scales(scales: np.ndarray, width: int) -> np.ndarray:
    result = np.asarray(scales, dtype=np.float64)
    if result.shape != (width,) or not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("Training scales must be a finite positive vector matching the output width.")
    return result


def target_scales(y: np.ndarray, zero_variance_tolerance: float = 0.0) -> np.ndarray:
    """Population SDs; near-constant outputs invalidate standardized comparisons."""
    targets = _matrix(y, "Training targets")
    if not np.isfinite(zero_variance_tolerance) or zero_variance_tolerance < 0:
        raise ValueError("Zero-variance tolerance must be finite and nonnegative.")
    scales = np.std(targets, axis=0, ddof=0)
    if np.any(scales <= zero_variance_tolerance):
        indices = np.flatnonzero(scales <= zero_variance_tolerance).tolist()
        raise ValueError(f"Undefined standardized score: constant training outputs {indices}.")
    return scales


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, scales: np.ndarray,
                       component_names: Sequence[str] | None = None) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Primary standardized scores plus physical-unit errors for each output.

    R2 remains undefined (NaN) for a constant scored output; macro R2 is reported
    only if all components have a defined denominator. No artificial finite R2
    or percentage errors for zero-valued components are introduced.
    """
    truth, prediction = _matrix(y_true, "y_true"), _matrix(y_pred, "y_pred")
    if prediction.shape != truth.shape:
        raise ValueError("Truth and prediction shapes must match exactly.")
    sigma = _scales(scales, truth.shape[1])
    names = list(component_names) if component_names is not None else [str(i) for i in range(truth.shape[1])]
    if len(names) != truth.shape[1] or len(set(names)) != len(names):
        raise ValueError("Component names must be unique and match the output width.")
    errors = prediction - truth
    mse = np.mean(errors ** 2, axis=0)
    mae = np.mean(np.abs(errors), axis=0)
    nmse = mse / sigma ** 2
    variance_sum = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    r2 = np.full(truth.shape[1], np.nan)
    varying = variance_sum > 0
    r2[varying] = 1 - np.sum(errors ** 2, axis=0)[varying] / variance_sum[varying]
    aggregate = {"nMSE": float(nmse.mean()), "nRMSE": float(np.sqrt(nmse.mean())),
                 "nMAE": float(np.mean(mae / sigma)),
                 "macro_R2": float(r2.mean()) if np.all(varying) else float("nan")}
    components = [{"component": name, "component_index": j, "MSE": float(mse[j]),
                   "RMSE": float(np.sqrt(mse[j])), "MAE": float(mae[j]),
                   "bias": float(errors[:, j].mean()),
                   "nMSE": float(nmse[j]), "nRMSE": float(np.sqrt(nmse[j])),
                   "nMAE": float(mae[j] / sigma[j]), "R2": float(r2[j]),
                   "training_SD": float(sigma[j])} for j, name in enumerate(names)]
    return aggregate, components


def physics_metrics(predictions: np.ndarray, residuals: np.ndarray, scales: np.ndarray,
                    *, conservation_tolerance: float, nonnegative_tolerance: float | np.ndarray) -> dict[str, float]:
    """Summarize declared balance residuals and concentration non-negativity.

    Residual columns must be supplied in the same documented units for every
    model. The L2 residual is a numerical diagnostic of that declared operator.
    """
    values, balances = _matrix(predictions, "predictions"), _matrix(residuals, "residuals")
    if len(values) != len(balances):
        raise ValueError("Balance residuals must align with prediction rows.")
    sigma = _scales(scales, values.shape[1])
    nn_tolerance = np.broadcast_to(np.asarray(nonnegative_tolerance, dtype=float), (values.shape[1],))
    if not np.isfinite(conservation_tolerance) or conservation_tolerance < 0 or not np.all(np.isfinite(nn_tolerance)) or np.any(nn_tolerance < 0):
        raise ValueError("Physical violation tolerances must be finite and nonnegative.")
    conservation = np.linalg.norm(balances, axis=1)
    negative = np.minimum(values / sigma, 0)
    negative_magnitude = np.sum(np.abs(negative), axis=1)
    return {"conservation_violation_rate": float(np.mean(conservation > conservation_tolerance)),
            "conservation_mean_l2": float(conservation.mean()),
            "conservation_median_l2": float(np.median(conservation)),
            "conservation_max_l2": float(conservation.max()),
            "nonnegative_violation_rate": float(np.mean(np.any(values < -nn_tolerance, axis=1))),
            "nonnegative_component_rate": float(np.mean(values < -nn_tolerance)),
            "negative_mean_standardized_l1": float(negative_magnitude.mean()),
            "negative_median_standardized_l1": float(np.median(negative_magnitude)),
            "negative_max_standardized_l1": float(negative_magnitude.max()),
            "minimum_concentration": float(values.min())}


def prediction_displacement(raw: np.ndarray, constrained: np.ndarray, scales: np.ndarray) -> dict[str, float]:
    """Paired standardized correction size before any water-quality aggregation."""
    first, second = _matrix(raw, "raw"), _matrix(constrained, "constrained")
    if first.shape != second.shape:
        raise ValueError("Paired predictions must have matching shapes.")
    sigma = _scales(scales, first.shape[1])
    norms = np.linalg.norm((second - first) / sigma, axis=1)
    return {"displacement_mean_standardized_l2": float(norms.mean()),
            "displacement_median_standardized_l2": float(np.median(norms)),
            "displacement_max_standardized_l2": float(norms.max())}


def master_nested_splits(n_rows: int, sample_sizes: Sequence[int], n_folds: int, seed: int) -> dict[str, Any]:
    """Persistent balanced folds in one shuffled nested order shared by models.

    A row never changes its outer-fold identifier when the sample pool expands.
    Every split is expressed in original row indices, so it can be archived and
    applied unchanged to inputs, targets, operating conditions and references.
    """
    sizes = [int(size) for size in sample_sizes]
    if n_rows < 1 or n_folds < 2 or not sizes or sorted(set(sizes)) != sizes or sizes[0] < n_folds or sizes[-1] > n_rows:
        raise ValueError("Nested sizes must increase strictly, fit the pool, and contain every fold.")
    permutation = np.random.default_rng(seed).permutation(n_rows)
    fold_ids = np.empty(n_rows, dtype=int)
    fold_ids[permutation] = np.arange(n_rows) % n_folds
    splits = []
    for size in sizes:
        selected = permutation[:size]
        for fold in range(n_folds):
            mask = fold_ids[selected] == fold
            splits.append({"sample_size": size, "fold": fold,
                           "train_idx": selected[~mask], "test_idx": selected[mask]})
    return {"permutation": permutation, "fold_ids": fold_ids, "splits": splits}


def benchmark_latency(call: Callable[[np.ndarray], Any], X: np.ndarray, *, batch_size: int,
                      warmup_runs: int, measured_runs: int) -> dict[str, Any]:
    """Fixed-size cycling batches; retain each duration and report median latency."""
    inputs = _matrix(X, "Timing inputs")
    if batch_size < 1 or warmup_runs < 0 or measured_runs < 1:
        raise ValueError("Timing requires positive batch/repetition counts and nonnegative warmups.")
    batch = inputs[np.arange(batch_size) % len(inputs)]
    for _ in range(warmup_runs):
        call(batch)
    durations = []
    for _ in range(measured_runs):
        started = perf_counter()
        call(batch)
        durations.append(perf_counter() - started)
    median = float(np.median(durations))
    return {"batch_size": batch_size, "unique_source_rows": min(batch_size, len(inputs)),
            "warmup_runs": warmup_runs, "measured_runs": measured_runs,
            "median_batch_seconds": median, "median_ms_per_sample": 1000 * median / batch_size,
            "batch_seconds": durations}


def fold_summary(values: Sequence[float]) -> dict[str, float | int]:
    """Descriptive mean and sample SD, with no independence or interval claim."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("Fold summaries require a nonempty finite vector.")
    return {"mean": float(array.mean()), "sample_SD": float(array.std(ddof=1)) if len(array) > 1 else float("nan"),
            "n_folds": len(array), "minimum": float(array.min()), "maximum": float(array.max())}


def normalized_learning_curve_auc(sample_sizes: Sequence[int], errors: Sequence[float], *, log_scale: bool) -> float:
    """Trapezoidal error area divided by the observed size-axis span.

    A log axis gives comparable weight to multiplicative increases in available
    training data. The value is descriptive and lower values mean less error.
    """
    sizes, values = np.asarray(sample_sizes, dtype=float), np.asarray(errors, dtype=float)
    if sizes.ndim != 1 or sizes.shape != values.shape or len(sizes) < 2 or not np.all(np.isfinite(sizes)) or not np.all(np.isfinite(values)) or np.any(sizes <= 0) or np.any(np.diff(sizes) <= 0) or np.any(values < 0):
        raise ValueError("Learning curves require increasing positive sizes and aligned nonnegative errors.")
    axis = np.log(sizes) if log_scale else sizes
    # NumPy 1.x and 2.x compatibility without evaluating a removed fallback.
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(values, axis) / (axis[-1] - axis[0]))


def generalization_gap(training_score: float, validation_score: float, *, larger_is_better: bool = False) -> float:
    """Positive means training performance exceeds validation performance."""
    if not np.all(np.isfinite([training_score, validation_score])):
        raise ValueError("Generalization scores must be finite.")
    return float(training_score - validation_score if larger_is_better else validation_score - training_score)


def prediction_stability(prediction_replicates: np.ndarray, scales: np.ndarray) -> dict[str, float]:
    """Between-seed variability on identical cases, normalized by training SDs."""
    values = np.asarray(prediction_replicates, dtype=float)
    if values.ndim != 3 or values.shape[0] < 2 or min(values.shape[1:]) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("Stability needs at least two finite [seed, sample, component] replicates.")
    sigma = _scales(scales, values.shape[2])
    variation = np.std(values, axis=0, ddof=1) / sigma
    return {"stability_mean_standardized_SD": float(variation.mean()),
            "stability_rms_standardized_SD": float(np.sqrt(np.mean(variation ** 2))),
            "stability_max_standardized_SD": float(variation.max()),
            "stability_replicates": int(values.shape[0])}


def ood_exceedance(X: np.ndarray, lower_bounds: np.ndarray, upper_bounds: np.ndarray) -> dict[str, np.ndarray]:
    """Per-case distance beyond the declared input hyperrectangle in range units."""
    inputs = _matrix(X, "OOD inputs")
    lower, upper = np.asarray(lower_bounds, dtype=float), np.asarray(upper_bounds, dtype=float)
    if lower.shape != (inputs.shape[1],) or upper.shape != lower.shape or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(upper <= lower):
        raise ValueError("OOD bounds must be finite ordered vectors matching input columns.")
    widths = upper - lower
    excursions = np.maximum(np.maximum((lower - inputs) / widths, (inputs - upper) / widths), 0)
    return {"normalized_exceedance": excursions, "perturbed_feature_count": np.sum(excursions > 0, axis=1),
            "maximum_normalized_exceedance": excursions.max(axis=1), "outside_domain": np.any(excursions > 0, axis=1)}


def paired_bootstrap(y_true: np.ndarray, proposed: np.ndarray, baseline: np.ndarray, scales: np.ndarray,
                     *, n_resamples: int, confidence_level: float, seed: int) -> dict[str, float | int | str]:
    """Paired case-bootstrap interval for proposed-minus-baseline aggregate nRMSE.

    Rows (complete plant-wide vectors) are resampled together for both learners.
    Appropriate only for independently generated scored cases; correlated folds
    or overlapping learning-curve rows must never be supplied as observations.
    """
    truth, first, second = _matrix(y_true, "truth"), _matrix(proposed, "proposed"), _matrix(baseline, "baseline")
    if truth.shape != first.shape or truth.shape != second.shape:
        raise ValueError("All paired arrays must have the same shape.")
    if n_resamples < 1 or not 0 < confidence_level < 1:
        raise ValueError("Bootstrap budget must be positive and confidence level between zero and one.")
    sigma = _scales(scales, truth.shape[1])
    first_loss = np.mean(((first - truth) / sigma) ** 2, axis=1)
    second_loss = np.mean(((second - truth) / sigma) ** 2, axis=1)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples)
    for iteration in range(n_resamples):
        rows = rng.integers(0, len(truth), size=len(truth))
        differences[iteration] = np.sqrt(first_loss[rows].mean()) - np.sqrt(second_loss[rows].mean())
    alpha = (1 - confidence_level) / 2
    low, high = np.quantile(differences, [alpha, 1 - alpha])
    return {"delta_nRMSE": float(np.sqrt(first_loss.mean()) - np.sqrt(second_loss.mean())),
            "ci_lower": float(low), "ci_upper": float(high), "confidence_level": confidence_level,
            "n_resamples": n_resamples, "n_cases": len(truth),
            "interpretation": "Case uncertainty conditional on fixed fitted models"}


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm family-wise adjustment for prespecified valid independent-case tests."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("P values must be a nonempty finite vector in [0, 1].")
    order = np.argsort(values, kind="stable")
    adjusted = np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values))))
    result = np.empty_like(values)
    result[order] = np.minimum(adjusted, 1)
    return result
