"""Validation physical."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from extended_icsor.physics import NetworkLayout
import math
import numpy as np
from .model_config import PLANT_PARAMETERS
DEFAULT_CLARIFIER_VOLUME = float(PLANT_PARAMETERS["clarifier"]["layer_volume"] * PLANT_PARAMETERS["clarifier"]["layer_count"])


def reduce_mechanistic_responses(
    responses: np.ndarray,
    layer_count: int,
    *,
    layer_volumes_m3: np.ndarray | None = None,
) -> np.ndarray:
    """Map full mechanistic responses to ``(m,c_1,...,c_N,g_E,g_U,M_cl)``.

    The full response remains the immutable generation/checkpoint format.  The
    returned array is the statistical response and replaces all layer-wise TSS
    coordinates by their volume-weighted clarifier solids inventory.
    """
    from extended_icsor.definitions import N_COMPONENTS
    from extended_icsor.definitions import N_STAGES

    count = int(layer_count)
    if count < 1 or count != layer_count:
        raise ValueError("layer_count must be a positive integer")
    values = np.asarray(responses, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    shared_count = (N_STAGES + 3) * N_COMPONENTS
    expected = shared_count + count
    if (
        values.ndim != 2
        or values.shape[1] != expected
        or (not np.all(np.isfinite(values)))
    ):
        raise ValueError(
            f"mechanistic responses must be finite with {expected} coordinates"
        )
    if layer_volumes_m3 is None:
        volumes = np.full(count, DEFAULT_CLARIFIER_VOLUME / count)
    else:
        volumes = np.asarray(layer_volumes_m3, dtype=np.float64)
    if (
        volumes.shape != (count,)
        or not np.all(np.isfinite(volumes))
        or np.any(volumes <= 0.0)
    ):
        raise ValueError(
            "layer_volumes_m3 must contain one positive finite volume per layer"
        )
    if not np.all(volumes == volumes[0]):
        raise ValueError(
            "layer_volumes_m3 must be equal because the reduced projection uses an equal-volume layer envelope"
        )
    inventory = values[:, shared_count:] @ volumes
    reduced = np.concatenate((values[:, :shared_count], inventory[:, None]), axis=1)
    return reduced[0] if single else reduced


def _operators(
    controls: np.ndarray,
    influent: np.ndarray,
    layout: NetworkLayout,
    overflow_tss_closure: float | None = None,
    clarifier_volume_m3: float | None = None,
):
    from extended_icsor.definitions import INVARIANT_MATRIX
    from extended_icsor.definitions import TSS_VECTOR
    from extended_icsor.physics import build_network_operators

    return build_network_operators(
        influent,
        internal_recycle=float(controls[4]),
        return_recycle=float(controls[5]),
        waste_fraction=float(controls[6]),
        invariant_operator=INVARIANT_MATRIX,
        tss_weights=TSS_VECTOR,
        layout=layout,
        overflow_tss_closure=overflow_tss_closure,
        clarifier_volume_m3=clarifier_volume_m3 or DEFAULT_CLARIFIER_VOLUME,
    )


def response_coordinate_names(layout: NetworkLayout) -> tuple[str, ...]:
    from extended_icsor.definitions import COMPONENTS

    names = [f"mixer:{name}" for name in COMPONENTS]
    for stage in range(layout.stage_count):
        names.extend((f"reactor_{stage + 1}:{name}" for name in COMPONENTS))
    names.extend((f"overflow_flow:{name}" for name in COMPONENTS))
    names.extend((f"underflow_flow:{name}" for name in COMPONENTS))
    names.append("clarifier_inventory:TSS_mass")
    return tuple(names)


def detailed_violation_record(
    method: str,
    case: str,
    state: np.ndarray,
    controls: np.ndarray,
    influent: np.ndarray,
    layout: NetworkLayout,
    equality_scale: np.ndarray,
    inequality_scale: np.ndarray,
    state_scale: np.ndarray,
    overflow_tss_closure: float | None = None,
) -> dict[str, object]:
    from extended_icsor.definitions import INVARIANT_MATRIX
    from extended_icsor.definitions import N_COMPONENTS
    from extended_icsor.definitions import TSS_VECTOR
    from extended_icsor.plant import PHYSICAL_BALANCE_TOLERANCE

    operators = _operators(
        controls, influent, layout, overflow_tss_closure=overflow_tss_closure
    )
    equality_physical = operators.equality_matrix @ state - operators.equality_rhs
    equality = equality_physical / equality_scale
    inequality_physical = operators.inequality_matrix @ state
    inequality = inequality_physical / inequality_scale
    particulate_inequality = inequality[: len(layout.particulate_indices)]
    inventory_inequality = inequality[len(layout.particulate_indices) :]
    negative = np.maximum(-state / state_scale, 0.0)
    invariant_count = INVARIANT_MATRIX.shape[0]
    family_slices = {
        "mixer_component": slice(0, N_COMPONENTS),
        "reactor_invariant": slice(
            N_COMPONENTS, N_COMPONENTS + layout.stage_count * invariant_count
        ),
        "clarifier_component": slice(
            N_COMPONENTS + layout.stage_count * invariant_count,
            2 * N_COMPONENTS + layout.stage_count * invariant_count,
        ),
        "soluble_passthrough": slice(
            2 * N_COMPONENTS + layout.stage_count * invariant_count,
            2 * N_COMPONENTS
            + layout.stage_count * invariant_count
            + len(layout.soluble_indices),
        ),
    }
    if overflow_tss_closure is not None:
        family_slices["overflow_tss_closure"] = slice(
            equality_physical.size - 1, equality_physical.size
        )
    family_maxima = {
        name: float(np.max(np.abs(equality[index])))
        for name, index in family_slices.items()
    }
    overflow = state[layout.overflow_flow_slice]
    underflow = state[layout.underflow_flow_slice]
    q_u = float(controls[5] + controls[6])
    external_terms = np.vstack(
        (
            INVARIANT_MATRIX @ influent,
            -(INVARIANT_MATRIX @ overflow),
            -(controls[6] / q_u) * (INVARIANT_MATRIX @ underflow),
        )
    )
    external_scaled = np.abs(np.sum(external_terms, axis=0)) / np.maximum(
        1.0, np.max(np.abs(external_terms), axis=0)
    )
    family_maxima["external_invariant"] = float(np.max(external_scaled))
    base_equality_count = equality.size - int(overflow_tss_closure is not None)
    combined_mass = np.concatenate(
        (np.abs(equality[:base_equality_count]), external_scaled)
    )
    names = response_coordinate_names(layout)
    negative_indices = np.flatnonzero(negative > 1e-10)
    nonlinear_status = "not_applicable_to_reduced_response"
    nonlinear_max = math.nan
    rate_negativity = math.nan
    return {
        "case": case,
        "method": method,
        "mass_conservation_violation_max": float(np.max(combined_mass)),
        "mass_conservation_violation_count": int(
            np.count_nonzero(combined_mass > PHYSICAL_BALANCE_TOLERANCE)
        ),
        **{f"mass_{name}_max": value for name, value in family_maxima.items()},
        "mass_physical_residual_max": float(np.max(np.abs(equality_physical))),
        "network_inequality_violation_max": float(np.max(np.maximum(inequality, 0.0))),
        "network_inequality_violation_count": int(np.count_nonzero(inequality > 1e-08)),
        "particulate_densification_violation_max": float(
            np.max(np.maximum(particulate_inequality, 0.0))
        ),
        "clarifier_inventory_bound_violation_max": float(
            np.max(np.maximum(inventory_inequality, 0.0))
        ),
        "overflow_tss_closure_mg_L": math.nan
        if overflow_tss_closure is None
        else float(overflow_tss_closure),
        "overflow_tss_closure_residual_g_m3": math.nan
        if overflow_tss_closure is None
        else float(
            TSS_VECTOR @ overflow / (1.0 - float(controls[6]))
            - float(overflow_tss_closure)
        ),
        "overflow_tss_closure_scaled_residual": math.nan
        if overflow_tss_closure is None
        else float(equality[-1]),
        "nonnegativity_violation_max": float(np.max(negative)),
        "nonnegativity_violation_count": int(np.count_nonzero(negative > 1e-10)),
        "negative_coordinates": ";".join((names[index] for index in negative_indices)),
        "minimum_coordinate": float(np.min(state)),
        "nonlinear_balance_residual_max": nonlinear_max,
        "rate_nonnegativity_violation_max": rate_negativity,
        "nonlinear_audit_status": nonlinear_status,
    }

