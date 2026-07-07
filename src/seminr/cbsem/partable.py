"""Free-parameter table for covariance-based models (lavaan std.lv semantics).

Replicates lavaan's flat parameter table under seminr's call (``std.lv=TRUE``,
no meanstructure, single group): all loadings free, every latent (residual)
variance fixed to 1, auto covariances for exogenous-latent pairs and pure-outcome
pairs, item residual variances free (single-item constructs fixed to 0), plus any
user item-error covariances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import (
    ItemAssociations,
    association_items,
    association_pairs,
)

ParamMatrixName = Literal["lambda", "theta", "psi", "beta"]
ParamOp = Literal["=~", "~", "~~"]


@dataclass(frozen=True)
class ParTableRow:
    """One parameter-table row, mirroring lavaan's flat table."""

    id: int
    lhs: str
    op: ParamOp
    rhs: str
    #: lavaan free index (1-based); 0 for fixed parameters.
    free: int


@dataclass(frozen=True)
class FreeParamRef:
    """Location of a free parameter inside the LISREL model matrices."""

    matrix: ParamMatrixName
    row: int
    col: int
    lhs: str
    op: ParamOp
    rhs: str


@dataclass(frozen=True)
class CbsemParTable:
    """The parameter table plus free-parameter references for a CBSEM model."""

    latents: list[str]
    observed: list[str]
    rows: list[ParTableRow]
    #: Free parameters in lavaan free-index order (``free_params[k]`` has index k+1).
    free_params: list[FreeParamRef]
    #: Observed vars carrying a fixed-zero residual variance (single-item constructs).
    fixed_zero_theta_diag: list[int] = field(default_factory=list)
    structural_model: SmMatrix | None = None


def build_par_table(
    mm_matrix: MmMatrix,
    *,
    structural_model: SmMatrix | None = None,
    item_associations: ItemAssociations | None = None,
) -> CbsemParTable:
    """Build the std.lv free-parameter table for a CBSEM/CFA model."""
    latents = mm_matrix.all_constructs()
    latent_set = set(latents)

    # Observed vars: mm items in row order (skipping latent "items" of HOCs),
    # then association-only variables in appearance order.
    observed: list[str] = []
    observed_set: set[str] = set()
    for row in mm_matrix.to_rows():
        if row.measurement in latent_set:
            continue
        if row.measurement not in observed_set:
            observed_set.add(row.measurement)
            observed.append(row.measurement)
    for item in association_items(item_associations):
        if item not in latent_set and item not in observed_set:
            observed_set.add(item)
            observed.append(item)

    latent_index = {name: i for i, name in enumerate(latents)}
    observed_index = {name: i for i, name in enumerate(observed)}

    rows: list[ParTableRow] = []
    free_params: list[FreeParamRef] = []
    fixed_zero_theta_diag: list[int] = []
    id_counter = 0
    free_counter = 0

    def add_free(
        lhs: str, op: ParamOp, rhs: str, matrix: ParamMatrixName, row: int, col: int
    ) -> None:
        nonlocal id_counter, free_counter
        id_counter += 1
        free_counter += 1
        rows.append(ParTableRow(id=id_counter, lhs=lhs, op=op, rhs=rhs, free=free_counter))
        free_params.append(FreeParamRef(matrix=matrix, row=row, col=col, lhs=lhs, op=op, rhs=rhs))

    def add_fixed(lhs: str, op: ParamOp, rhs: str) -> None:
        nonlocal id_counter
        id_counter += 1
        rows.append(ParTableRow(id=id_counter, lhs=lhs, op=op, rhs=rhs, free=0))

    # 1. Measurement blocks in mm order; single-item error fixed to zero inline.
    for construct in latents:
        items = mm_matrix.construct_items(construct)
        col = latent_index[construct]
        for item in items:
            if item in latent_set:
                # Higher-order measurement: dim = b * HOC lives in beta[dim, HOC].
                add_free(construct, "=~", item, "beta", latent_index[item], col)
            else:
                add_free(construct, "=~", item, "lambda", observed_index[item], col)
        if len(items) == 1 and items[0] not in latent_set:
            idx = observed_index[items[0]]
            add_fixed(items[0], "~~", items[0])
            fixed_zero_theta_diag.append(idx)

    # 2. Regressions per endogenous construct in target order.
    if structural_model is not None and not structural_model.is_empty():
        for outcome in structural_model.all_endogenous():
            for source in structural_model.construct_antecedents(outcome):
                add_free(outcome, "~", source, "beta", latent_index[outcome], latent_index[source])

    # 3. User item-error covariances. lavaanify reorients each pair to model
    #    declaration order (earlier observed variable on the lhs), regardless of
    #    the alphabetical order used in the syntax string.
    for pair in association_pairs(item_associations):
        if observed_index[pair[0]] <= observed_index[pair[1]]:
            a, b = pair[0], pair[1]
        else:
            a, b = pair[1], pair[0]
        add_free(a, "~~", b, "theta", observed_index[a], observed_index[b])

    # 4. Auto residual variances for observed vars not already fixed.
    fixed_diag = set(fixed_zero_theta_diag)
    for ov in observed:
        idx = observed_index[ov]
        if idx in fixed_diag:
            continue
        add_free(ov, "~~", ov, "theta", idx, idx)

    # 5. Latent variances all fixed to 1 (std.lv), endogenous included.
    for latent in latents:
        add_fixed(latent, "~~", latent)

    # 6. Free latent covariances: exogenous pairs, then pure-outcome pairs.
    #    Endogenous = target of a regression or a higher-order dimension.
    hoc_dims = set(mm_matrix.rows_for_items(latents).all_items())
    endogenous: set[str] = set(hoc_dims)
    regression_sources: set[str] = set()
    regression_targets: set[str] = set()
    if structural_model is not None:
        for target in structural_model.all_endogenous():
            endogenous.add(target)
            regression_targets.add(target)
        for source in structural_model.all_exogenous():
            regression_sources.add(source)

    exogenous = [latent for latent in latents if latent not in endogenous]
    for i in range(len(exogenous)):
        for j in range(i + 1, len(exogenous)):
            add_free(
                exogenous[i],
                "~~",
                exogenous[j],
                "psi",
                latent_index[exogenous[i]],
                latent_index[exogenous[j]],
            )

    # Pure outcomes: regression targets that are never predictors nor HOC dims.
    pure_y = [
        latent
        for latent in latents
        if latent in regression_targets
        and latent not in regression_sources
        and latent not in hoc_dims
    ]
    for i in range(len(pure_y)):
        for j in range(i + 1, len(pure_y)):
            add_free(
                pure_y[i],
                "~~",
                pure_y[j],
                "psi",
                latent_index[pure_y[i]],
                latent_index[pure_y[j]],
            )

    return CbsemParTable(
        latents=latents,
        observed=observed,
        rows=rows,
        free_params=free_params,
        fixed_zero_theta_diag=fixed_zero_theta_diag,
        structural_model=structural_model,
    )
