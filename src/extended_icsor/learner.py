"""Plant-wide Extended ICSOR without an operating optimization problem."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from functools import partial

import numpy as np
import pandas as pd
from scipy import linalg

from .definitions import INVARIANT_MATRIX, TSS_VECTOR, COMPONENTS, COMPOSITE_MATRIX
from .model_config import PLANT_PARAMETERS
from .physical_audit import response_coordinate_names, detailed_violation_record
from .physics import NetworkLayout, PhysicalProjector, build_network_operators, fit_network_row_scales
from .parallel import effective_workers, parallel_map
from .regression import QuadraticFeatureMap, QuadraticSurrogate, LogOverflowTSSClosure, SurrogateValidationError

LAYOUT = NetworkLayout(layer_count=int(PLANT_PARAMETERS["clarifier"]["layer_count"]))
RESPONSE_NAMES = response_coordinate_names(LAYOUT)
INPUT_NAMES = ("H", "a_3", "a_4", "a_5", "r_I", "r_R", "w")
FEATURE_NAMES = INPUT_NAMES + tuple(COMPONENTS)


def basis_names() -> tuple[str, ...]:
    controls, influent = INPUT_NAMES, tuple(COMPONENTS)
    names = ["intercept", *controls, *influent]
    names += [f"{a}*{b}" for i, a in enumerate(controls) for b in controls[i:]]
    names += [f"{a}*{b}" for i, a in enumerate(influent) for b in influent[i:]]
    names += [f"{a}*{b}" for a in controls for b in influent]
    return ("1", *(f"standardized[{name}]" for name in names[1:]))


def to_concentrations(X, Y) -> dict[str, np.ndarray]:
    """Recover concentrations from the normalized-flow response coordinates."""
    x, single = _inputs(X)
    y = np.atleast_2d(np.asarray(Y, dtype=float))
    if y.shape != (len(x), LAYOUT.state_size):
        raise ValueError("Response rows and input rows must agree")
    values = {
        "mixer": y[:, LAYOUT.mixer_slice].copy(),
        "reactors": np.stack([y[:, LAYOUT.reactor_slice(stage)] for stage in range(LAYOUT.stage_count)], axis=1),
        "overflow": y[:, LAYOUT.overflow_flow_slice] / (1. - x[:, 6, None]),
        "underflow": y[:, LAYOUT.underflow_flow_slice] / (x[:, 5, None] + x[:, 6, None]),
        "clarifier_inventory": y[:, LAYOUT.inventory_index].copy(),
    }
    return {key: value[0] for key, value in values.items()} if single else values


def to_composites(X, Y) -> dict[str, np.ndarray]:
    """Return COD, TN, TP and TSS (in this order) for concentration blocks."""
    concentrations = to_concentrations(X, Y)
    return {key: value @ COMPOSITE_MATRIX.T for key, value in concentrations.items() if key != "clarifier_inventory"}


def _configuration(overrides: dict | None) -> dict:
    result = deepcopy(PLANT_PARAMETERS["learner"])
    if overrides:
        settings = overrides.get("learner", overrides.get("surrogate", overrides))
        result.update({key: value for key, value in settings.items() if key != "projection"})
        result["projection"].update(settings.get("projection", {}))
    return result


def _inputs(values) -> tuple[np.ndarray, bool]:
    x = np.asarray(values, dtype=float)
    single = x.ndim == 1
    if single:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != 27 or not np.isfinite(x).all():
        raise ValueError("Inputs must be finite with 27 columns (seven controls and twenty influent components).")
    if np.any(x[:, 0] <= 0) or np.any(x[:, 1:4] < 0) or np.any(x[:, 1:4] > 1):
        raise ValueError("Invalid hydraulic retention time or aeration setting")
    if np.any(x[:, 4:6] < 0) or np.any(x[:, 6] <= 0) or np.any(x[:, 6] >= 1) or np.any(x[:, 7:] < 0):
        raise ValueError("Invalid recycle/waste ratio or negative influent concentration")
    return x, single


def _scale(values: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    reference = np.maximum(1., np.max(np.abs(values), axis=0))
    if np.any(scale <= tolerance * reference):
        raise SurrogateValidationError("Training responses must have nonzero variance in every coordinate")
    return center, scale


def _ridge_path(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, penalties: np.ndarray, tolerance: float):
    """Exact SVD ridge path, with an unpenalized intercept, for fold selection.

    Centering eliminates the intercept analytically. Thin SVD avoids repeated
    augmented factorizations; the final frozen estimator uses audited QR/SVD.
    """
    features = QuadraticFeatureMap.fit(train_x[:, :7], train_x[:, 7:], variance_relative_tolerance=tolerance)
    a = features.transform(train_x[:, :7], train_x[:, 7:])[:, 1:]
    a_mean = a.mean(axis=0)
    a = a - a_mean
    valid_a = features.transform(valid_x[:, :7], valid_x[:, 7:])[:, 1:] - a_mean
    center, scale = _scale(train_y, tolerance)
    target = (train_y - center) / scale
    u, singular, vt = linalg.svd(a, full_matrices=False, check_finite=True)
    transformed = u.T @ target
    valid_basis = valid_a @ vt.T
    for penalty in penalties:
        factors = singular / (singular ** 2 + train_x.shape[0] * float(penalty))
        standardized = (valid_basis * factors[None, :]) @ transformed
        yield center + scale * standardized, scale


def _one_standard_error(scores: np.ndarray, penalties: np.ndarray) -> int:
    means = scores.mean(axis=0)
    standard_error = scores.std(axis=0, ddof=1) / np.sqrt(scores.shape[0])
    best = int(np.argmin(means))
    eligible = np.flatnonzero(means <= means[best] + standard_error[best])
    return int(eligible[np.argmax(penalties[eligible])])


def _score_ridge_fold(valid, *, x, y, log_target, penalties, tolerance, reference):
    """Fit one independent fold, reusing its decomposition for every penalty."""
    train = np.setdiff1d(np.arange(len(x)), valid, assume_unique=True)
    joined = np.concatenate((y[train], log_target[train]), axis=1)
    response_scores = np.empty(len(penalties))
    closure_scores = np.empty(len(penalties))
    raw = np.empty((len(valid), len(penalties), y.shape[1]))
    closure = np.empty((len(valid), len(penalties)))
    for column, (prediction, training_scale) in enumerate(
        _ridge_path(x[train], joined, x[valid], penalties, tolerance)
    ):
        raw_prediction = prediction[:, :-1]
        log_prediction = prediction[:, -1]
        response_scores[column] = np.sqrt(
            np.mean(((raw_prediction - y[valid]) / training_scale[:-1]) ** 2)
        )
        closure_scores[column] = np.sqrt(np.mean((log_prediction - log_target[valid, 0]) ** 2))
        raw[:, column, :] = raw_prediction
        closure[:, column] = reference * np.exp(log_prediction)
    return response_scores, closure_scores, raw, closure


def _project_rows(rows, *, layout, volume, state_scale, equality_scale, inequality_scale,
                  projection_config, raise_on_failure):
    """Each batch owns its projector; every row retains the audited cold solve."""
    projector = PhysicalProjector(state_scale, equality_scale, inequality_scale, **projection_config)
    return _project_rows_with_projector(rows, projector=projector, layout=layout, volume=volume,
                                        raise_on_failure=raise_on_failure)


def _project_rows_with_projector(rows, *, projector, layout, volume, raise_on_failure):
    start, x, raw, closure = rows
    predictions = np.empty_like(raw)
    records = []
    for index, (input_row, raw_row) in enumerate(zip(x, raw)):
        operators = build_network_operators(
            input_row[7:], internal_recycle=input_row[4], return_recycle=input_row[5],
            waste_fraction=input_row[6], invariant_operator=INVARIANT_MATRIX, tss_weights=TSS_VECTOR,
            layout=layout, clarifier_volume_m3=volume, overflow_tss_closure=closure[index],
        )
        result = projector.project(
            raw_row, operators.equality_matrix, operators.equality_rhs, operators.inequality_matrix,
            raise_on_failure=raise_on_failure,
        )
        predictions[index] = result.state if result.accepted else np.nan
        records.append({
            "sample": start + index, "accepted": result.accepted,
            "overflow_tss_closure": float(closure[index]),
            "correction_norm": float(np.linalg.norm(result.displacement)), **result.diagnostics.as_dict(),
        })
    return predictions, records


def _audit_rows(rows, *, method, layout, equality_scale, inequality_scale, state_scale):
    start, x, values, closure = rows
    records = []
    for index, (input_row, response_row) in enumerate(zip(x, values)):
        if not np.isfinite(response_row).all():
            records.append({"case": str(start + index), "method": method, "audit_status": "prediction_failed"})
            continue
        records.append(detailed_violation_record(
            method, str(start + index), response_row, input_row[:7], input_row[7:], layout,
            equality_scale, inequality_scale, state_scale, None if closure is None else closure[index],
        ))
    return records


class ExtendedICSOR:
    """Quadratic ridge + positive overflow closure + audited joint projection.

    All fitted quantities use the rows passed to fit. No fitting, scaling or
    ridge selection occurs during prediction. Common physical repair of other
    learners uses project_raw with this same frozen closure and physical scales.
    """

    def __init__(self, config: dict | None = None):
        self.config = _configuration(config)
        self.layout = LAYOUT
        self.clarifier_volume_m3 = float(PLANT_PARAMETERS["clarifier"]["layer_count"] * PLANT_PARAMETERS["clarifier"]["layer_volume"])

    def fit(self, X, Y, *, fixed_penalties: tuple[float, float] | None = None):
        x, _ = _inputs(X)
        y = np.asarray(Y, dtype=float)
        if y.shape != (len(x), self.layout.state_size) or not np.isfinite(y).all():
            raise ValueError(f"Responses must be finite with shape ({len(x)}, {self.layout.state_size})")
        folds = int(self.config["fold_count"])
        if folds < 2 or len(x) < max(6, 2 * folds):
            raise ValueError("Training requires at least six rows and at least two rows per fold")
        penalties = np.asarray(self.config["ridge_grid"], dtype=float)
        if fixed_penalties is not None:
            penalties = np.unique(np.asarray(fixed_penalties, dtype=float))
        if penalties.ndim != 1 or len(penalties) == 0 or np.any(penalties <= 0) or not np.isfinite(penalties).all():
            raise ValueError("ridge_grid must contain positive finite penalties")
        tolerance = float(self.config["variance_relative_tolerance"])
        reference = float(self.config["overflow_reference_concentration"])
        overflow_tss = y[:, self.layout.overflow_flow_slice] @ TSS_VECTOR / (1. - x[:, 6])
        if np.any(overflow_tss <= 0):
            raise ValueError("Training overflow TSS must be strictly positive for the log closure")
        log_target = np.log(overflow_tss / reference)[:, None]
        permutation = np.random.default_rng(int(self.config["fold_seed"])).permutation(len(x))
        split = np.array_split(permutation, folds)
        response_scores = np.empty((folds, len(penalties)))
        closure_scores = np.empty_like(response_scores)
        closure_oof_grid = np.empty((len(x), len(penalties)))
        raw_oof_grid = np.empty((len(x), len(penalties), y.shape[1]))
        fold_results = parallel_map(
            partial(_score_ridge_fold, x=x, y=y, log_target=log_target, penalties=penalties,
                    tolerance=tolerance, reference=reference),
            split, workers=self.config.get("inner_workers", 1), desc="ICSOR ridge/closure folds",
        )
        for fold, (valid, result) in enumerate(zip(split, fold_results)):
            response_scores[fold], closure_scores[fold], raw, closure = result
            raw_oof_grid[valid, :, :] = raw
            closure_oof_grid[valid, :] = closure
        response_index = _one_standard_error(response_scores, penalties) if fixed_penalties is None else int(np.flatnonzero(penalties == fixed_penalties[0])[0])
        closure_index = _one_standard_error(closure_scores, penalties) if fixed_penalties is None else int(np.flatnonzero(penalties == fixed_penalties[1])[0])
        self.ridge_penalty_ = float(penalties[response_index])
        self.closure_ridge_penalty_ = float(penalties[closure_index])
        self.oof_raw_predictions_ = raw_oof_grid[:, response_index, :]
        self.oof_overflow_tss_ = closure_oof_grid[:, closure_index]
        self.model_ = QuadraticSurrogate.fit_ridge(x[:, :7], x[:, 7:], y, ridge_penalty=self.ridge_penalty_, variance_relative_tolerance=tolerance)
        self.closure_ = LogOverflowTSSClosure.fit_ridge(x[:, :7], x[:, 7:], overflow_tss, ridge_penalty=self.closure_ridge_penalty_, reference_concentration=reference, variance_relative_tolerance=tolerance)
        self.state_scale_ = self.model_.response_scale.copy()
        self.row_scales_ = fit_network_row_scales(y, x[:, 7:], internal_recycle=x[:, 4], return_recycle=x[:, 5], waste_fraction=x[:, 6], invariant_operator=INVARIANT_MATRIX, tss_weights=TSS_VECTOR, layout=self.layout, clarifier_volume_m3=self.clarifier_volume_m3, overflow_tss_closure=self.oof_overflow_tss_)
        self.projector_ = PhysicalProjector(self.state_scale_, self.row_scales_.equality, self.row_scales_.inequality, **self.config["projection"])
        self.cv_results_ = pd.DataFrame({"ridge_penalty": penalties, "response_mean_nrmse": response_scores.mean(axis=0), "response_standard_error": response_scores.std(axis=0, ddof=1) / np.sqrt(folds), "closure_mean_log_rmse": closure_scores.mean(axis=0), "closure_standard_error": closure_scores.std(axis=0, ddof=1) / np.sqrt(folds), "response_selected": np.arange(len(penalties)) == response_index, "closure_selected": np.arange(len(penalties)) == closure_index})
        self.fitted_sample_count_ = len(x)
        return self

    def _fitted(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("ExtendedICSOR must be fitted before prediction")

    def predict_raw(self, X):
        self._fitted()
        x, single = _inputs(X)
        values = self.model_.predict(x[:, :7], x[:, 7:])
        return values[0] if single else values

    def predict_overflow_tss(self, X):
        self._fitted()
        x, single = _inputs(X)
        values = self.closure_.predict(x[:, :7], x[:, 7:])
        return float(values[0]) if single else values

    def _row_batches(self, x, values, closure):
        """Avoid process overhead for small predictions and bound task payloads."""
        chunk_size = int(self.config.get("projection_chunk_size", 32))
        if chunk_size < 1:
            raise ValueError("projection_chunk_size must be a positive integer")
        workers = effective_workers(self.config.get("projection_workers", 1))
        if workers == 1 or len(x) < max(8, 2 * chunk_size):
            return 1, [(0, x, values, closure)]
        return workers, [
            (start, x[start:start + chunk_size], values[start:start + chunk_size],
             None if closure is None else closure[start:start + chunk_size])
            for start in range(0, len(x), chunk_size)
        ]

    def project_raw(self, X, raw, *, return_diagnostics: bool = False, raise_on_failure: bool = True):
        self._fitted()
        x, single = _inputs(X)
        values = np.asarray(raw, dtype=float)
        if values.ndim == 1:
            values = values[None, :]
        if values.shape != (len(x), self.layout.state_size) or not np.isfinite(values).all():
            raise ValueError("Raw prediction dimensions or finite-value contract failed")
        closure = np.asarray(self.closure_.predict(x[:, :7], x[:, 7:]))
        workers, batches = self._row_batches(x, values, closure)
        if workers == 1:
            batch_results = [_project_rows_with_projector(
                batches[0], projector=self.projector_, layout=self.layout, volume=self.clarifier_volume_m3,
                raise_on_failure=raise_on_failure,
            )]
        else:
            batch_results = parallel_map(
                partial(_project_rows, layout=self.layout, volume=self.clarifier_volume_m3,
                        state_scale=self.state_scale_, equality_scale=self.row_scales_.equality,
                        inequality_scale=self.row_scales_.inequality,
                        projection_config=self.config["projection"], raise_on_failure=raise_on_failure),
                batches, workers=workers, desc="ICSOR projection batches",
            )
        predictions = np.concatenate([result[0] for result in batch_results], axis=0)
        records = [record for result in batch_results for record in result[1]]
        result_values = predictions[0] if single else predictions
        return (result_values, pd.DataFrame(records)) if return_diagnostics else result_values

    def predict(self, X, *, return_diagnostics: bool = False, raise_on_failure: bool = True):
        return self.project_raw(X, self.predict_raw(X), return_diagnostics=return_diagnostics, raise_on_failure=raise_on_failure)

    def audit(self, X, Y, *, method: str = "prediction", include_closure: bool = False) -> pd.DataFrame:
        self._fitted()
        x, _ = _inputs(X)
        values = np.atleast_2d(np.asarray(Y, dtype=float))
        if values.shape != (len(x), self.layout.state_size):
            raise ValueError("Physical audit dimensions do not match")
        closure = self.predict_overflow_tss(x) if include_closure else None
        # Remove the closure's scale row when assessing a raw unconstrained learner.
        scales = self.row_scales_.equality if include_closure else self.row_scales_.equality[:-1]
        workers, batches = self._row_batches(x, values, closure)
        batch_results = parallel_map(
            partial(_audit_rows, method=method, layout=self.layout, equality_scale=scales,
                    inequality_scale=self.row_scales_.inequality, state_scale=self.state_scale_),
            batches, workers=workers, desc="ICSOR physical audit batches",
        )
        records = [record for result in batch_results for record in result]
        return pd.DataFrame(records)

    def coefficient_table(self) -> pd.DataFrame:
        self._fitted()
        # Coefficients are in standardized complete quadratic coordinates.
        labels = basis_names()
        return pd.DataFrame(self.model_.coefficients.T, index=labels, columns=RESPONSE_NAMES).rename_axis("basis_term").reset_index()

    def interpretation_metadata(self) -> dict:
        self._fitted()
        feature_map = self.model_.feature_map
        return {
            "basis_names": list(basis_names()), "feature_names": list(FEATURE_NAMES),
            "response_names": list(RESPONSE_NAMES),
            "coefficient_convention": "standardized response coefficients for an intercept and standardized nonconstant quadratic basis; controls/influents are standardized before forming products",
            "decision_center": feature_map.decision_center.tolist(), "decision_scale": feature_map.decision_scale.tolist(),
            "influent_center": feature_map.influent_center.tolist(), "influent_scale": feature_map.influent_scale.tolist(),
            "term_center": feature_map.term_center.tolist(), "term_scale": feature_map.term_scale.tolist(),
            "response_center": self.model_.response_center.tolist(), "response_scale": self.state_scale_.tolist(),
            "coefficients": self.model_.coefficients.tolist(),
            "overflow_closure_coefficients": self.closure_.model.coefficients.tolist(),
            "overflow_reference_concentration": self.closure_.reference_concentration,
            "equality_scale": self.row_scales_.equality.tolist(), "inequality_scale": self.row_scales_.inequality.tolist(),
            "fitting_diagnostics": self.fitting_diagnostics(),
        }

    def physical_residuals(self, X, Y, *, include_closure: bool = False) -> dict[str, np.ndarray]:
        """Return dimensionless residual arrays under frozen training scales."""
        self._fitted()
        x, _ = _inputs(X)
        values = np.atleast_2d(np.asarray(Y, dtype=float))
        if values.shape != (len(x), self.layout.state_size):
            raise ValueError("Physical audit dimensions do not match")
        closure = self.predict_overflow_tss(x) if include_closure else None
        # Evaluate the same ordered linear operators in batches. Constructing
        # dense matrices (and validating invariant rank) for every scored row
        # is unnecessary when the layout and invariant operator are frozen.
        mixer = values[:, self.layout.mixer_slice]
        final = values[:, self.layout.reactor_slice(self.layout.stage_count - 1)]
        overflow = values[:, self.layout.overflow_flow_slice]
        underflow = values[:, self.layout.underflow_flow_slice]
        inventory = values[:, self.layout.inventory_index]
        r_internal, r_return, waste = x[:, 4], x[:, 5], x[:, 6]
        q_primary = 1. + r_internal + r_return
        q_clarifier, q_underflow, q_effluent = 1. + r_return, r_return + waste, 1. - waste
        equality_blocks = [
            q_primary[:, None] * mixer - r_internal[:, None] * final
            - (r_return / q_underflow)[:, None] * underflow - x[:, 7:],
        ]
        previous_invariant = mixer @ INVARIANT_MATRIX.T
        for stage in range(self.layout.stage_count):
            current_invariant = values[:, self.layout.reactor_slice(stage)] @ INVARIANT_MATRIX.T
            equality_blocks.append(current_invariant - previous_invariant)
            previous_invariant = current_invariant
        soluble = list(self.layout.soluble_indices)
        equality_blocks.extend([
            overflow + underflow - q_clarifier[:, None] * final,
            underflow[:, soluble] - q_underflow[:, None] * final[:, soluble],
        ])
        overflow_tss_flow, underflow_tss_flow = overflow @ TSS_VECTOR, underflow @ TSS_VECTOR
        if closure is not None:
            equality_blocks.append((overflow_tss_flow - q_effluent * closure)[:, None])
        equality_scale = self.row_scales_.equality if include_closure else self.row_scales_.equality[:-1]
        equality = np.concatenate(equality_blocks, axis=1) / equality_scale
        endpoint_volume = self.clarifier_volume_m3 / self.layout.layer_count
        remaining_volume = self.clarifier_volume_m3 - endpoint_volume
        particulate = list(self.layout.particulate_indices)
        inequality = np.column_stack([
            q_underflow[:, None] * final[:, particulate] - underflow[:, particulate],
            q_underflow * remaining_volume * overflow_tss_flow
            + q_effluent * endpoint_volume * underflow_tss_flow - q_effluent * q_underflow * inventory,
            q_effluent * q_underflow * inventory - q_underflow * endpoint_volume * overflow_tss_flow
            - q_effluent * remaining_volume * underflow_tss_flow,
        ]) / self.row_scales_.inequality
        # A dense operator times a nonfinite response marks the entire residual
        # row invalid; retain that behavior for diagnostic continuation.
        nonfinite = ~np.isfinite(values).all(axis=1)
        equality[nonfinite], inequality[nonfinite] = np.nan, np.nan
        return {"equality": equality, "inequality": inequality,
                "nonnegativity": np.maximum(-values / self.state_scale_, 0.)}

    def to_concentrations(self, X, Y):
        return to_concentrations(X, Y)

    def to_composites(self, X, Y):
        return to_composites(X, Y)

    def fitting_diagnostics(self) -> dict:
        self._fitted()
        return {"training_rows": self.fitted_sample_count_, "ridge_penalty": self.ridge_penalty_, "closure_ridge_penalty": self.closure_ridge_penalty_, "response": asdict(self.model_.diagnostics), "overflow_closure": asdict(self.closure_.model.diagnostics)}
