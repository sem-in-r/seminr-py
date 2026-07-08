"""Re-estimate a fitted PLS model with selectively overridden inputs.

Ports seminr-ts ``src/estimate/rerun.ts`` (seminr's ``rerun.pls_model``,
estimate_pls.R:227-300): every argument defaults to the value stored on the
fitted model, so ``rerun(model)`` reproduces the original estimation exactly and
each keyword overrides a single input (data, measurement/structural model, the
inner-weighting scheme, the missing-data strategy, or a numeric setting).

PLS-MGA (:mod:`seminr.mga.estimate_pls_mga`) reuses this to re-estimate each
group; Slice 18 only reviews/exposes it as a public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from seminr.estimate.estimate_pls import MissingDataStrategy, PlsModel, estimate_pls

if TYPE_CHECKING:
    from seminr.estimate.data import DatasetLike
    from seminr.estimate.schemes import InnerWeightsFn
    from seminr.model.sm_matrix import SmMatrix
    from seminr.specify.constructs import MeasurementModel
    from seminr.specify.relationships import SMRow


def rerun(
    model: PlsModel,
    *,
    data: DatasetLike | None = None,
    measurement_model: MeasurementModel | None = None,
    structural_model: SmMatrix | list[SMRow] | None = None,
    inner_weights: InnerWeightsFn | None = None,
    missing: MissingDataStrategy | None = None,
    missing_value: float | None = None,
    max_it: int | None = None,
    stop_criterion: int | None = None,
) -> PlsModel:
    """Re-estimate ``model``, overriding only the supplied inputs."""
    return estimate_pls(
        model.rawdata if data is None else data,
        model.measurement_model if measurement_model is None else measurement_model,
        model.structural_model if structural_model is None else structural_model,
        inner_weights=model.inner_weights if inner_weights is None else inner_weights,
        missing=model.missing if missing is None else missing,
        missing_value=model.settings.missing_value if missing_value is None else missing_value,
        max_it=model.settings.max_it if max_it is None else max_it,
        stop_criterion=model.settings.stop_criterion if stop_criterion is None else stop_criterion,
    )
