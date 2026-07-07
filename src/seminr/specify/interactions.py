"""Interaction terms and the three generation methods (specify_interactions.R).

``interaction_term(iv, moderator, method, weights)`` returns an
:class:`InteractionSpec` whose ``build`` closure is invoked at estimation time
(mirroring R's promise pattern) with an :class:`InteractionContext`; each method
returns the generated item columns plus the mmMatrix rows measuring the
interaction construct. ``process_interactions`` runs every closure, appending
the columns to the estimation data and the rows to the mmMatrix.

- ``product_indicator``: all pairwise products of the z-scored IV and moderator
  items, named ``"ivItem*modItem"`` (IV item varies slowest).
- ``orthogonal``: those products residualized (via OLS with intercept) on the
  **unscaled** original IV+moderator items; the coefficients are kept as
  ``ortho_coefs``.
- ``two_stage``: a single column of first-stage construct-score products named
  ``"IV*Moderator_intxn"``. The first stage runs :func:`simple_pls` with its
  defaults (seminr does not forward ``max_it``).

``quadratic_term(iv, ...)`` is ``interaction_term(iv, iv, ...)`` with a
**two_stage** default method, matching seminr's ``quadratic_term()``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from seminr.estimate.data import Dataset, select_columns
from seminr.estimate.schemes import InnerWeightsFn, path_weighting
from seminr.estimate.simple_pls import simple_pls
from seminr.math import stats
from seminr.math.solve import ols
from seminr.model.mm_matrix import MmMatrix, MMRow
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import WeightMarker, composite, mode_A


@dataclass(frozen=True)
class InteractionContext:
    """Runtime context handed to an interaction ``build`` closure."""

    #: Cleaned estimation data (measured items only).
    data: Dataset
    #: mmMatrix of the non-interaction constructs.
    mm_matrix: MmMatrix
    structural_model: SmMatrix
    inner_weights: InnerWeightsFn


@dataclass(frozen=True)
class InteractionResult:
    """Columns + mmMatrix rows produced by one interaction method."""

    name: str
    #: Generated item columns to append to the estimation data.
    data: Dataset
    #: mmMatrix rows measuring the interaction construct.
    mm: list[MMRow]
    iv_name: str
    moderator_name: str
    #: Orthogonalization coefficients per product item (orthogonal method only).
    ortho_coefs: dict[str, dict[str, float]] | None = None


#: A ``build`` closure: context in, generated columns/rows out.
InteractionBuildFn = Callable[[InteractionContext], InteractionResult]

#: A method closes over iv/moderator/weights, returning a ``build`` closure.
InteractionMethod = Callable[..., InteractionBuildFn]

#: Names of the builtin interaction methods (serializable across the worker boundary).
InteractionMethodName = Literal["product_indicator", "orthogonal", "two_stage"]


def _measure_interaction(name: str, items: Sequence[str], weights: WeightMarker) -> list[MMRow]:
    """Wrap generated interaction items as a composite (library.R measure_interaction)."""
    spec = composite(name, items, weights)
    return [MMRow(construct=name, measurement=item, type=spec.type) for item in spec.items]


@dataclass(frozen=True)
class _ProductItems:
    columns: list[str]
    values: npt.NDArray[np.float64]
    iv_items: list[str]
    moderator_items: list[str]


def _scaled_product_items(ctx: InteractionContext, iv: str, moderator: str) -> _ProductItems:
    """Pairwise products of the z-scored iv/moderator items (iv item varies slowest)."""
    iv_items = ctx.mm_matrix.construct_items(iv)
    moderator_items = ctx.mm_matrix.construct_items(moderator)
    iv_scaled = stats.standardize(select_columns(ctx.data, iv_items).values).values
    mod_scaled = stats.standardize(select_columns(ctx.data, moderator_items).values).values

    columns = [f"{a}*{b}" for a in iv_items for b in moderator_items]
    products = [
        iv_scaled[:, i] * mod_scaled[:, j]
        for i in range(len(iv_items))
        for j in range(len(moderator_items))
    ]
    values = np.column_stack(products) if products else np.empty((ctx.data.n_obs, 0))
    return _ProductItems(columns, values, iv_items, moderator_items)


def product_indicator(
    iv: str, moderator: str, weights: WeightMarker = mode_A
) -> InteractionBuildFn:
    """Scaled product-indicator method (Henseler & Chin 2010)."""

    def build(ctx: InteractionContext) -> InteractionResult:
        name = f"{iv}*{moderator}"
        products = _scaled_product_items(ctx, iv, moderator)
        return InteractionResult(
            name=name,
            data=Dataset(tuple(products.columns), np.ascontiguousarray(products.values)),
            mm=_measure_interaction(name, products.columns, weights),
            iv_name=iv,
            moderator_name=moderator,
        )

    return build


def orthogonal(iv: str, moderator: str, weights: WeightMarker = mode_A) -> InteractionBuildFn:
    """Orthogonalized products: residuals of each product on the unscaled main-effect items."""

    def build(ctx: InteractionContext) -> InteractionResult:
        name = f"{iv}*{moderator}"
        products = _scaled_product_items(ctx, iv, moderator)
        predictors = [*products.iv_items, *products.moderator_items]

        # design matrix with intercept, using ORIGINAL (unscaled) item values
        predictor_data = select_columns(ctx.data, predictors).values
        x = np.column_stack([np.ones(ctx.data.n_obs), predictor_data])

        residuals = products.values.copy()
        ortho_coefs: dict[str, dict[str, float]] = {}
        for j, column in enumerate(products.columns):
            y = products.values[:, j]
            beta = ols(x, y)
            coefs = {"(Intercept)": float(beta[0])}
            for k, p in enumerate(predictors):
                coefs[p] = float(beta[k + 1])
            ortho_coefs[column] = coefs
            residuals[:, j] = y - x @ beta

        return InteractionResult(
            name=name,
            data=Dataset(tuple(products.columns), np.ascontiguousarray(residuals)),
            mm=_measure_interaction(name, products.columns, weights),
            iv_name=iv,
            moderator_name=moderator,
            ortho_coefs=ortho_coefs,
        )

    return build


def two_stage(iv: str, moderator: str, weights: WeightMarker = mode_A) -> InteractionBuildFn:
    """Two-stage method: a single product column of first-stage construct scores."""

    def build(ctx: InteractionContext) -> InteractionResult:
        name = f"{iv}*{moderator}"
        main_effects_sm = ctx.structural_model.remove_paths_from(
            ctx.structural_model.all_interactions()
        )
        first_stage = simple_pls(
            ctx.data, main_effects_sm, ctx.mm_matrix, inner_weights=ctx.inner_weights
        )
        scores = first_stage.construct_scores
        iv_scores = scores.column(iv)
        mod_scores = scores.column(moderator)
        column = f"{name}_intxn"
        values = (iv_scores * mod_scores).reshape(-1, 1)
        return InteractionResult(
            name=name,
            data=Dataset((column,), np.ascontiguousarray(values)),
            mm=_measure_interaction(name, [column], weights),
            iv_name=iv,
            moderator_name=moderator,
        )

    return build


_BUILTIN_METHOD_NAMES: dict[InteractionMethod, InteractionMethodName] = {
    product_indicator: "product_indicator",
    orthogonal: "orthogonal",
    two_stage: "two_stage",
}


def interaction_method_from_name(name: InteractionMethodName) -> InteractionMethod:
    """Look up a builtin interaction method by its serialized name."""
    if name == "product_indicator":
        return product_indicator
    if name == "orthogonal":
        return orthogonal
    return two_stage


@dataclass(frozen=True)
class InteractionSpec:
    """An interaction construct in the measurement model (``kind == "interaction"``).

    ``build`` is the estimation-time closure; ``iv``/``moderator``/``weights``
    and ``method_name`` are recorded so the spec can be reconstructed by name
    across the worker boundary (``method_name`` is ``None`` for a custom method).
    """

    name: str
    build: InteractionBuildFn
    iv: str
    moderator: str
    weights: WeightMarker
    method_name: InteractionMethodName | None = None
    kind: Literal["interaction"] = "interaction"


def interaction_term(
    iv: str,
    moderator: str,
    method: InteractionMethod = product_indicator,
    weights: WeightMarker = mode_A,
) -> InteractionSpec:
    """Specify an interaction construct, as seminr's ``interaction_term()``.

    The ``method`` is invoked lazily (inside ``build``) rather than at
    construction: a custom, non-builtin method is only recognised by *identity*
    against the builtin registry, never called, so ``method_name`` can be
    resolved (``None`` for a custom method) without ever executing it -- the
    serializer relies on this to reject custom methods that cannot cross the
    parallel worker boundary.
    """

    def build(ctx: InteractionContext) -> InteractionResult:
        return method(iv, moderator, weights)(ctx)

    return InteractionSpec(
        name=f"{iv}*{moderator}",
        build=build,
        iv=iv,
        moderator=moderator,
        weights=weights,
        method_name=_BUILTIN_METHOD_NAMES.get(method),
    )


def quadratic_term(
    iv: str,
    method: InteractionMethod = two_stage,
    weights: WeightMarker = mode_A,
) -> InteractionSpec:
    """Quadratic term: a construct's interaction with itself; default method two_stage.

    Matches seminr's ``quadratic_term()`` (whose default is two_stage, not
    product_indicator).
    """
    return interaction_term(iv, iv, method, weights)


@dataclass(frozen=True)
class InteractionParams:
    """Per-interaction parameters attached to an estimated model."""

    iv_name: str
    moderator_name: str
    ortho_coefs: dict[str, dict[str, float]] | None = None


@dataclass(frozen=True)
class ProcessedInteractions:
    """Augmented data + mmMatrix + per-interaction parameters."""

    data: Dataset
    mm_matrix: MmMatrix
    interaction_params: dict[str, InteractionParams]


def process_interactions(
    interactions: Sequence[InteractionSpec],
    data: Dataset,
    mm_matrix: MmMatrix,
    structural_model: SmMatrix,
    inner_weights: InnerWeightsFn = path_weighting,
) -> ProcessedInteractions:
    """Invoke every interaction closure, as seminr's ``process_interactions()``.

    Appends the generated columns to the data and the measuring rows to the
    mmMatrix, collecting each interaction's parameters by name.
    """
    if not interactions:
        return ProcessedInteractions(data, mm_matrix, {})

    ctx = InteractionContext(data, mm_matrix, structural_model, inner_weights)
    columns = list(data.columns)
    blocks = [data.values]
    mm = mm_matrix
    interaction_params: dict[str, InteractionParams] = {}

    for spec in interactions:
        result = spec.build(ctx)
        columns.extend(result.data.columns)
        blocks.append(result.data.values)
        mm = mm.append_rows(result.mm)
        interaction_params[result.name] = InteractionParams(
            iv_name=result.iv_name,
            moderator_name=result.moderator_name,
            ortho_coefs=result.ortho_coefs,
        )

    augmented = Dataset(tuple(columns), np.ascontiguousarray(np.column_stack(blocks)))
    return ProcessedInteractions(augmented, mm, interaction_params)
