import logging
import math
from pathlib import Path

import msgspec
import polars as pl
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from dfrc_analysis.sharpness.params import resolve_params
from dfrc_analysis.sharpness.playability import (
    balance_score,
    forgiveness,
    playability,
    suggest_cap,
)
from dfrc_analysis.sharpness.registry import VARIANTS, find_variant
from dfrc_analysis.sharpness.tree import Tree
from dfrc_analysis.sharpness.variants import Variant, VariantResult
from dfrc_analysis.web.dto import (
    BASE_METRICS,
    AnalysisRequest,
    AnalysisResponse,
    ColumnInfo,
    ColumnStats,
    CompareColumn,
    CompareRequest,
    CompareResponse,
    CompareRow,
    ParamMap,
    SharpnessValues,
    summarize,
    tree_dto,
    variant_info,
)
from dfrc_analysis.web.loader import KEY_SEPARATOR, load_trees

logger = logging.getLogger(__name__)

ANALYSIS_DIR = Path("analysis")
MIN_CORRELATION_ROWS = 3


def create_app(analysis_dir: Path = ANALYSIS_DIR) -> FastAPI:
    """Build the API app; analysis files are loaded once and kept on app.state."""
    trees = load_trees(analysis_dir)
    app = FastAPI(title="DFRC sharpness viewer")
    app.state.trees = dict(sorted(trees.items(), key=lambda item: _key_order(item[0])))
    app.state.summaries = {
        key: summarize(tree) for key, tree in app.state.trees.items()
    }
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_api_route("/api/positions", list_positions, methods=["GET"])
    app.add_api_route("/api/variants", list_variants, methods=["GET"])
    app.add_api_route("/api/positions/{key}/analysis", analyze, methods=["POST"])
    app.add_api_route("/api/compare", compare, methods=["POST"])
    return app


def _key_order(key: str) -> tuple[str, int, int, str]:
    run, _, stem = key.rpartition(KEY_SEPARATOR)
    return (run, 0, int(stem), key) if stem.isdigit() else (run, 1, 0, key)


def json_response(obj: object, status_code: int = 200) -> Response:
    return Response(
        msgspec.json.encode(obj),
        status_code=status_code,
        media_type="application/json",
    )


async def _http_error(request: Request, exc: Exception) -> Response:
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    logger.warning(
        "%s %s -> %d: %s",
        request.method,
        request.url.path,
        exc.status_code,
        exc.detail,
    )
    return json_response({"error": exc.detail}, exc.status_code)


def _get_tree(request: Request, key: str) -> Tree:
    tree = request.app.state.trees.get(key)
    if tree is None:
        raise HTTPException(404, f"unknown position: {key}")
    return tree


def _get_variant(name: str) -> Variant:
    try:
        return find_variant(name)
    except KeyError:
        raise HTTPException(404, f"unknown variant: {name}") from None


def _decode[T](body: bytes, model: type[T]) -> T:
    try:
        return msgspec.json.decode(body, type=model)
    except msgspec.DecodeError as e:
        raise HTTPException(422, str(e)) from e


def _resolve(variant: Variant, raw: ParamMap) -> ParamMap:
    try:
        return resolve_params(variant.params, raw)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _compute(variant: Variant, tree: Tree, params: ParamMap) -> VariantResult:
    try:
        return variant.compute(tree, params)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _default_label(variant: Variant, params: ParamMap) -> str:
    changed = [
        f"{spec.key}={params[spec.key]}"
        for spec in variant.params
        if params[spec.key] != spec.default
    ]
    return f"{variant.name} ({', '.join(changed)})" if changed else variant.name


async def list_positions(request: Request) -> Response:
    return json_response(list(request.app.state.summaries.values()))


async def list_variants() -> Response:
    return json_response([variant_info(variant) for variant in VARIANTS])


async def analyze(key: str, request: Request) -> Response:
    tree = _get_tree(request, key)
    body = _decode(await request.body(), AnalysisRequest)
    variant = _get_variant(body.variant)
    params = _resolve(variant, body.params)
    result = _compute(variant, tree, params)
    return json_response(
        AnalysisResponse(
            position=request.app.state.summaries[key],
            variant=variant.name,
            params=params,
            white=result.white,
            black=result.black,
            total=result.total,
            metrics=[*BASE_METRICS, *variant.metrics],
            tree=tree_dto(tree.root, variant, result),
        ),
    )


async def compare(request: Request) -> Response:
    body = _decode(await request.body(), CompareRequest)
    columns = []
    for column in body.columns:
        variant = _get_variant(column.variant)
        params = _resolve(variant, column.params)
        if column.cap <= column.good:
            raise HTTPException(422, "cap must be greater than good")
        label = column.label or _default_label(variant, params)
        columns.append((variant, params, label))

    summaries = request.app.state.summaries
    trees = [
        t
        for t in request.app.state.trees.values()
        if body.include_root_only or summaries[t.key].status != "root_only"
    ]
    results = [[_compute(v, tree, p) for v, p, _ in columns] for tree in trees]
    balances = [
        balance_score(tree.root.eval_cp, tree.root.mate, body.balance_threshold)
        for tree in trees
    ]
    values = [
        [_values(r, balance, spec) for r, spec in zip(row, body.columns, strict=True)]
        for row, balance in zip(results, balances, strict=True)
    ]
    rows = [
        CompareRow(summaries[tree.key], row, balance)
        for tree, row, balance in zip(trees, values, balances, strict=True)
    ]
    infos = [
        ColumnInfo(
            label,
            variant.name,
            params,
            _column_stats(spec, [row[i] for row in values], balances),
        )
        for i, ((variant, params, label), spec) in enumerate(
            zip(columns, body.columns, strict=True),
        )
    ]
    return json_response(
        CompareResponse(
            columns=infos,
            rows=rows,
            correlations=_correlations(
                [[r.total for r in row] for row in results],
                len(columns),
            ),
        ),
    )


def _values(
    result: VariantResult,
    balance: float | None,
    spec: CompareColumn,
) -> SharpnessValues:
    score = forgiveness(result.total, spec.good, spec.cap, spec.shape)
    return SharpnessValues(
        result.white,
        result.total,
        result.black,
        playability(balance, score),
        score,
    )


def _column_stats(
    spec: CompareColumn,
    values: list[SharpnessValues],
    balances: list[float | None],
) -> ColumnStats:
    totals = [v.total for v in values if v.total is not None]
    data = [
        (b, v.playability, v.forgiveness)
        for b, v in zip(balances, values, strict=True)
        if v.total is not None
    ]
    corr_balance = corr_forgiveness = None
    if len(data) >= MIN_CORRELATION_ROWS:
        frame = pl.DataFrame(
            data,
            schema={
                "balance": pl.Float64,
                "playability": pl.Float64,
                "forgiveness": pl.Float64,
            },
            orient="row",
        )
        corr_balance = _spearman(frame, "playability", "balance")
        corr_forgiveness = _spearman(frame, "playability", "forgiveness")
    return ColumnStats(
        suggest_cap(totals, spec.good, spec.shape), corr_balance, corr_forgiveness
    )


def _correlations(
    totals: list[list[float | None]],
    n_columns: int,
) -> list[list[float | None]]:
    names = [f"c{i}" for i in range(n_columns)]
    frame = pl.DataFrame(
        totals,
        schema=dict.fromkeys(names, pl.Float64),
        orient="row",
    )
    return [[_spearman(frame, a, b) for b in names] for a in names]


def _spearman(frame: pl.DataFrame, a: str, b: str) -> float | None:
    pair = frame.select(list(dict.fromkeys((a, b)))).drop_nulls()
    if pair.height < MIN_CORRELATION_ROWS:
        return None
    value = pair.select(pl.corr(a, b, method="spearman")).item()
    if value is None or math.isnan(value):
        return None
    return float(value)
