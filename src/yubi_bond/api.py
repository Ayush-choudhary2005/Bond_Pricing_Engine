"""FastAPI service for high-precision bond pricing, risk, batching, and elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from yubi_bond import __version__
from yubi_bond.cashflows import CashFlowError, build_cashflows, slice_cashflows_for_settlement
from yubi_bond.daycount import DayCountError
from yubi_bond.elasticity import (
    ElasticityError,
    OrderObservation,
    fit_demand_elasticity,
    recommend_quote,
)
from yubi_bond.fast.batch import BatchItem, run_batch
from yubi_bond.models import (
    ApiError,
    FiniteDecimal,
    PriceRequest,
    PriceResponse,
    RiskRequest,
    RiskResponse,
    ScheduleRequest,
    TermSheet,
    YieldRequest,
    YieldResponse,
)
from yubi_bond.reference.pricing import PricingError, price_from_yield
from yubi_bond.reference.risk import analytic_risk
from yubi_bond.reference.yield_solver import YieldSolverError, yield_from_price
from yubi_bond.schedule import ScheduleError

MAX_BATCH_SIZE = 10_000
_WEB_INDEX = Path(__file__).parent / "web" / "index.html"

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version=__version__,
    description="Two-tier bond pricing engine: 40-digit Decimal reference + NumPy fast batch",
)


class DomainApiError(Exception):
    """Typed API error mapped to consistent ``{code, message, field?}`` JSON."""

    def __init__(
        self, code: str, message: str, *, status_code: int = 400, field: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.field = field


@app.exception_handler(DomainApiError)
async def _domain_error_handler(_request: Request, exc: DomainApiError) -> JSONResponse:
    body = ApiError(code=exc.code, message=exc.message, field=exc.field)
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(x) for x in first.get("loc", ())) or None
    msg = str(first.get("msg", "Request validation failed"))
    body = ApiError(code="VALIDATION_ERROR", message=msg, field=loc)
    return JSONResponse(status_code=422, content=body.model_dump())


class BatchItemRequest(BaseModel):
    term_sheet: dict[str, Any]
    settlement_date: date
    yield_rate: float | None = None
    price: float | None = None
    price_type: str = "clean"
    yield_convention: str = "periodic"


class BatchRequest(BaseModel):
    items: list[BatchItemRequest]
    mode: str = Field(default="price_risk", pattern="^(price|price_risk|yield)$")
    workers: int = Field(default=1, ge=1, le=8)


class OrderObservationIn(BaseModel):
    bond_id: str = "BOND"
    quote_price: float = Field(gt=0)
    fair_price: float = Field(gt=0)
    quantity: float = Field(gt=0)
    timestamp: str = ""


class ElasticityFitRequest(BaseModel):
    observations: list[OrderObservationIn]


class ElasticityQuoteRequest(BaseModel):
    term_sheet: TermSheet
    settlement_date: date
    fair_price: FiniteDecimal = Field(gt=Decimal("0"))
    observations: list[OrderObservationIn]
    cost: FiniteDecimal | None = None
    band: FiniteDecimal = Field(default=Decimal("0.02"), ge=Decimal("0"))


@app.get("/", response_class=HTMLResponse)
def web_ui() -> HTMLResponse:
    if _WEB_INDEX.exists():
        return HTMLResponse(content=_WEB_INDEX.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Yubi Bond Pricing Engine</h1>")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/price", response_model=PriceResponse)
def price_endpoint(req: PriceRequest) -> PriceResponse:
    try:
        res = price_from_yield(
            req.term_sheet, req.settlement_date, req.yield_rate, req.yield_convention
        )
    except (CashFlowError, DayCountError, ScheduleError) as exc:
        raise DomainApiError("SETTLEMENT_OR_SCHEDULE_ERROR", str(exc)) from exc
    except PricingError as exc:
        raise DomainApiError("PRICING_DOMAIN_ERROR", str(exc)) from exc

    return PriceResponse(
        isin=req.term_sheet.isin,
        settlement_date=req.settlement_date,
        clean_price=res.clean,
        dirty_price=res.dirty,
        accrued_interest=res.accrued,
        yield_rate=req.yield_rate,
        yield_convention=req.yield_convention,
    )


@app.post("/yield", response_model=YieldResponse)
def yield_endpoint(req: YieldRequest) -> YieldResponse:
    try:
        res = yield_from_price(
            req.term_sheet,
            req.settlement_date,
            req.price,
            req.price_type,
            req.yield_convention,
        )
    except (CashFlowError, DayCountError, ScheduleError) as exc:
        raise DomainApiError("SETTLEMENT_OR_SCHEDULE_ERROR", str(exc)) from exc
    except YieldSolverError as exc:
        raise DomainApiError("YIELD_SOLVER_ERROR", str(exc)) from exc

    return YieldResponse(
        isin=req.term_sheet.isin,
        settlement_date=req.settlement_date,
        yield_rate=res.yield_,
        yield_convention=req.yield_convention,
        iterations=res.iterations,
        residual=res.residual,
        converged=res.converged,
        method_used=res.method_used,
    )


@app.post("/risk", response_model=RiskResponse)
def risk_endpoint(req: RiskRequest) -> RiskResponse:
    try:
        res = analytic_risk(
            req.term_sheet, req.settlement_date, req.yield_rate, req.yield_convention
        )
    except (CashFlowError, DayCountError, ScheduleError) as exc:
        raise DomainApiError("SETTLEMENT_OR_SCHEDULE_ERROR", str(exc)) from exc
    except PricingError as exc:
        raise DomainApiError("PRICING_DOMAIN_ERROR", str(exc)) from exc

    return RiskResponse(
        isin=req.term_sheet.isin,
        settlement_date=req.settlement_date,
        clean_price=res.clean_price,
        dirty_price=res.dirty_price,
        accrued_interest=res.accrued_interest,
        macaulay_duration=res.macaulay_duration,
        modified_duration=res.modified_duration,
        convexity=res.convexity,
        dv01=res.dv01,
        yield_elasticity=res.yield_elasticity,
    )


@app.post("/schedule")
def schedule_endpoint(req: ScheduleRequest) -> dict[str, Any]:
    try:
        if req.settlement_date is not None:
            sc = slice_cashflows_for_settlement(req.term_sheet, req.settlement_date)
            flows = sc.cashflows
        else:
            flows = build_cashflows(req.term_sheet)
    except (CashFlowError, DayCountError, ScheduleError) as exc:
        raise DomainApiError("SETTLEMENT_OR_SCHEDULE_ERROR", str(exc)) from exc

    return {
        "isin": req.term_sheet.isin,
        "cashflows": [
            {
                "date": cf.date.isoformat(),
                "interest": str(cf.interest),
                "principal": str(cf.principal),
                "total": str(cf.total),
                "outstanding_before": str(cf.outstanding_before),
            }
            for cf in flows
        ],
    }


@app.post("/batch")
def batch_endpoint(req: BatchRequest) -> dict[str, Any]:
    if len(req.items) > MAX_BATCH_SIZE:
        raise DomainApiError(
            "BATCH_LIMIT_EXCEEDED",
            f"Batch size {len(req.items)} exceeds limit {MAX_BATCH_SIZE}",
            status_code=413,
            field="items",
        )
    items = [
        BatchItem(
            term_sheet=item.term_sheet,
            settlement_date=item.settlement_date,
            yield_rate=item.yield_rate,
            price=item.price,
            price_type=item.price_type,
            yield_convention=item.yield_convention,
        )
        for item in req.items
    ]
    results = run_batch(items, mode=req.mode, workers=req.workers)
    return {
        "count": len(results),
        "results": [
            {
                "index": r.index,
                "isin": r.isin,
                "ok": r.ok,
                "error_code": r.error_code,
                "error_message": r.error_message,
                "clean_price": r.clean_price,
                "dirty_price": r.dirty_price,
                "accrued_interest": r.accrued_interest,
                "yield_rate": r.yield_rate,
                "macaulay_duration": r.macaulay_duration,
                "modified_duration": r.modified_duration,
                "convexity": r.convexity,
                "dv01": r.dv01,
                "yield_elasticity": r.yield_elasticity,
            }
            for r in results
        ],
    }


@app.post("/elasticity/fit")
def elasticity_fit_endpoint(req: ElasticityFitRequest) -> dict[str, Any]:
    obs = [
        OrderObservation(
            bond_id=o.bond_id,
            quote_price=o.quote_price,
            fair_price=o.fair_price,
            quantity=o.quantity,
            timestamp=o.timestamp,
        )
        for o in req.observations
    ]
    try:
        est = fit_demand_elasticity(obs)
    except ElasticityError as exc:
        raise DomainApiError("ELASTICITY_ERROR", str(exc)) from exc
    return {
        "alpha": est.alpha,
        "epsilon": est.epsilon,
        "std_error": est.std_error,
        "ci_95": list(est.ci_95),
        "r_squared": est.r_squared,
        "sample_size": est.sample_size,
    }


@app.post("/elasticity/quote")
def elasticity_quote_endpoint(req: ElasticityQuoteRequest) -> dict[str, Any]:
    obs = [
        OrderObservation(
            bond_id=o.bond_id,
            quote_price=o.quote_price,
            fair_price=o.fair_price,
            quantity=o.quantity,
            timestamp=o.timestamp,
        )
        for o in req.observations
    ]
    try:
        est = fit_demand_elasticity(obs)
        rec = recommend_quote(
            req.term_sheet,
            req.settlement_date,
            req.fair_price,
            est,
            cost=req.cost,
            bounds=req.band,
        )
    except ElasticityError as exc:
        raise DomainApiError("ELASTICITY_ERROR", str(exc)) from exc
    return {
        "isin": req.term_sheet.isin,
        "recommended_price": str(rec.recommended_price),
        "uncapped_price": str(rec.uncapped_price) if rec.uncapped_price is not None else None,
        "lower_bound": str(rec.lower_bound),
        "upper_bound": str(rec.upper_bound),
        "clamped": rec.clamped,
        "epsilon": rec.epsilon,
    }
