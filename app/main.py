"""FastAPI application: single-step float64 CTR training with bounded staged
gradient merging, global-norm clipping, SGD and atomic rollback.

Run locally (CPU):

    PYTHONPATH=/tmp/ctr-pylibs uvicorn app.main:app --host 0.0.0.0 --port 8000

or with Docker Compose (see docker-compose.yml).
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from . import __version__
from .engine import (
    DTYPE,
    StepComputationError,
    SampleRecord,
    compare_paths,
    run_sharded_step,
)
from .models import (
    CompareRequest,
    ErrorBody,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ResetRequest,
    TrainRequest,
    TrainStepResponse,
)
from .state import state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("ctr-training")

app = FastAPI(
    title="CTR Sharded Gradient Training API",
    version=__version__,
    description=(
        "CPU PyTorch + float64 single-step CTR model training. "
        "Product-vector · query-vector logits, mean BCE over the whole step, "
        "per-product gradient merge, global L2 clipping and one SGD step. "
        "Bounded gradient staging with a reported peak row count and sample-read "
        "counter; failed/non-finite steps roll back the entire update."
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_records(samples) -> list[SampleRecord]:
    return [
        SampleRecord(product_id=s.product_id, query=list(s.query), label=s.label)
        for s in samples
    ]


def _to_shards(req: TrainRequest) -> list[list[SampleRecord]]:
    return [[SampleRecord(s.product_id, list(s.query), s.label) for s in shard]
            for shard in req.shards]


def _path_public(result, include_vectors: bool) -> dict:
    payload = {
        "grad_norm_before_clip": result.grad_norm_before_clip,
        "grad_norm_after_clip": result.grad_norm_after_clip,
        "clip_coef": result.clip_coef,
        "clip_applied": result.clip_applied,
        "loss_before_update": result.loss_before_update,
        "click_probs_before": result.click_probs_before,
        "click_probs_after": result.click_probs_after,
    }
    if include_vectors:
        payload["products_after"] = result.products_after.tolist()
        payload["grad_full"] = result.grad_full.tolist()
        payload["clipped_grad"] = result.clipped_grad.tolist()
    return payload


def _train_success_response(req: TrainRequest, report, step_before: int, step_after: int) -> TrainStepResponse:
    r = report.result
    return TrainStepResponse(
        ok=True,
        committed=True,
        rolled_back=False,
        step=step_after,
        step_before=step_before,
        step_after=step_after,
        lr=req.lr,
        clip_threshold=req.clip_threshold,
        max_staged_rows=req.max_staged_rows,
        num_shards=report.num_shards,
        num_samples=report.num_samples,
        shard_sample_counts=report.shard_sample_counts,
        product_ids_seen=report.product_ids_seen,
        distinct_products=len(report.product_ids_seen),
        grad_norm_before_clip=r.grad_norm_before_clip,
        grad_norm_after_clip=r.grad_norm_after_clip,
        clip_coef=r.clip_coef,
        clip_applied=r.clip_applied,
        peak_staged_rows=report.peak_staged_rows,
        sample_reads=report.sample_reads,
        flush_count=report.flush_count,
        loss_before_update=r.loss_before_update,
        click_probs_before=r.click_probs_before,
        click_probs_after=r.click_probs_after,
        shard_partials_raw=[
            {str(pid): row.tolist() for pid, row in partial.items()}
            for partial in report.shard_partials_raw
        ],
        merged_gradients={str(pid): g.tolist() for pid, g in report.merged_gradients.items()},
        products_after=r.products_after.tolist() if req.include_vectors else None,
        # Convenience aliases matching the task's reporting vocabulary.
        pre_clip_norm=r.grad_norm_before_clip,
        norm_before_clip=r.grad_norm_before_clip,
        pre_clip_grad_norm=r.grad_norm_before_clip,
        peak_staged_row_count=report.peak_staged_rows,
        samples_read=report.sample_reads,
    )


def _rollback_response(step_before: int, exc: Exception) -> TrainStepResponse:
    logger.warning("Training step failed and was rolled back: %s: %s", type(exc).__name__, exc)
    return TrainStepResponse(
        ok=False,
        committed=False,
        rolled_back=True,
        step=state.step,
        step_before=step_before,
        step_after=None,
        error=ErrorBody(type=type(exc).__name__, message=str(exc)),
        # Alias fields for clients that look for them.
        rollback=True,
        current_step=state.step,
    )


def _predict_with_products(products: torch.Tensor, req: PredictRequest) -> PredictResponse:
    n_products, dim = products.shape
    records = _to_records(req.samples)
    if not records:
        raise StepComputationError("predict requires at least one sample")
    pids = torch.empty(len(records), dtype=torch.long)
    queries = torch.empty((len(records), dim), dtype=DTYPE)
    for i, s in enumerate(records):
        pid = int(s.product_id)
        if pid < 0 or pid >= n_products:
            raise StepComputationError(
                f"product_id {pid} out of range [0, {n_products}) at sample {i}"
            )
        q = torch.as_tensor(list(s.query), dtype=DTYPE)
        if q.ndim != 1 or q.shape[0] != dim:
            raise StepComputationError(
                f"query dimension at sample {i} is {tuple(q.shape)}, expected ({dim},)"
            )
        if not bool(torch.isfinite(q).all()):
            raise StepComputationError(f"non-finite query at sample {i}")
        pids[i] = pid
        queries[i] = q
    with torch.no_grad():
        logits = (products[pids] * queries).sum(dim=1)
        if not bool(torch.isfinite(logits).all()):
            raise StepComputationError("non-finite logits while predicting")
        probs = torch.sigmoid(logits)
    return PredictResponse(
        step=state.step,
        n_products=n_products,
        dim=dim,
        dtype="float64",
        probabilities=[float(x) for x in probs.tolist()],
        logits=[float(x) for x in logits.tolist()],
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="ctr-sharded-training",
        version=__version__,
        dtype="float64",
        device="cpu",
        step=state.step,
    )


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "ctr-sharded-training",
        "version": __version__,
        "docs": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "health": "GET /health",
            "state": "GET /state?include_vectors=true",
            "reset": "POST /state/reset",
            "predict": "POST /predict  (alias POST /query)",
            "train_step": "POST /train/step",
            "compare_paths": "POST /train/compare",
        },
        "contract": {
            "sample": {"product_id": "int >= 0", "query": "float64-compatible list[float]", "label": "0|1"},
            "train_request": {
                "shards": "list[list[Sample]]",
                "lr": "float > 0",
                "clip_threshold": "float > 0 (global L2 norm cap)",
                "max_staged_rows": "int >= 1 (bounded staging table capacity)",
            },
            "reports": ["grad_norm_before_clip", "peak_staged_rows", "sample_reads"],
            "rollback": "on computation failure / non-finite values the whole step is restored",
        },
    }


@app.get("/state", tags=["state"])
def get_state(include_vectors: bool = True) -> dict:
    with state.lock:
        return state.status(include_vectors=include_vectors)


@app.post("/state/reset", tags=["state"])
def reset_state(req: ResetRequest | None = None) -> dict:
    body = req if req is not None else ResetRequest()
    with state.lock:
        cfg = state.reset(
            seed=body.seed,
            n_products=body.n_products,
            dim=body.dim,
            scale=body.scale,
        )
        payload = state.status(include_vectors=body.include_vectors)
    return {"ok": True, "reset": True, "config": asdict(cfg), **payload}


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
@app.post("/query", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest) -> PredictResponse | JSONResponse:
    with state.lock:
        try:
            return _predict_with_products(state.products, req)
        except StepComputationError as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}},
            )


@app.post("/train/step", response_model=TrainStepResponse, tags=["training"])
def train_step(req: TrainRequest) -> TrainStepResponse:
    """Run one full step: bounded sharded merge -> global clip -> SGD commit."""
    shards = _to_shards(req)
    with state.lock:
        snapshot = state.snapshot()
        step_before = snapshot[1]
        try:
            report = run_sharded_step(
                state.products,
                shards,
                lr=req.lr,
                clip_threshold=req.clip_threshold,
                max_staged_rows=req.max_staged_rows,
            )
        except Exception as exc:  # any failure -> restore the whole pre-step state
            state.restore(snapshot)
            return _rollback_response(step_before, exc)

        step_after = state.commit(report.result.products_after)
        return _train_success_response(req, report, step_before, step_after)


@app.post("/train/compare", tags=["training"], response_model=None)
def train_compare(req: CompareRequest) -> dict | JSONResponse:
    """Run the whole-batch reference and the sharded bounded-staging
    path from the SAME initial matrix and return the 1e-9 equivalence check.

    Does not mutate server state (unless ``initial_products`` is supplied, which
    is only used as the common starting matrix for the two local paths).
    """
    shards = _to_shards(req)
    flat_samples = [s for shard in shards for s in shard]

    with state.lock:
        if req.initial_products is not None:
            try:
                common0 = torch.as_tensor(req.initial_products, dtype=DTYPE)
                if common0.ndim != 2:
                    raise StepComputationError("initial_products must be a 2D matrix")
                if not bool(torch.isfinite(common0).all()):
                    raise StepComputationError("initial_products contain non-finite values")
            except StepComputationError as exc:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}},
                )
        else:
            common0 = state.products.detach().clone()

        try:
            ref, sharded, comparison = compare_paths(
                common0,
                flat_samples,
                shards,
                lr=req.lr,
                clip_threshold=req.clip_threshold,
                max_staged_rows=req.max_staged_rows,
            )
        except Exception as exc:
            logger.warning("compare failed: %s: %s", type(exc).__name__, exc)
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                },
            )

    return {
        "ok": True,
        "tolerance": comparison.tolerance,
        "common_initial_products": common0.tolist(),
        "request": {
            "lr": req.lr,
            "clip_threshold": req.clip_threshold,
            "max_staged_rows": req.max_staged_rows,
            "num_shards": len(shards),
            "num_samples": len(flat_samples),
        },
        "reference_whole_batch": {
            "path": "materialised-bce-mean-full-batch-compensated-merge-float64",
            **_path_public(ref, include_vectors=True),
        },
        "sharded_bounded_staging": {
            "path": "streaming-counting-reader-bounded-stage-merge-float64",
            **_path_public(sharded.result, include_vectors=True),
            "peak_staged_rows": sharded.peak_staged_rows,
            "sample_reads": sharded.sample_reads,
            "flush_count": sharded.flush_count,
            "shard_sample_counts": sharded.shard_sample_counts,
            "product_ids_seen": sharded.product_ids_seen,
            "shard_partials_raw": [
                {str(pid): row.tolist() for pid, row in partial.items()}
                for partial in sharded.shard_partials_raw
            ],
            "merged_gradients": {
                str(pid): g.tolist() for pid, g in sharded.merged_gradients.items()
            },
        },
        "comparison": {
            "tolerance": comparison.tolerance,
            "norm_abs_diff": comparison.norm_abs_diff,
            "max_param_abs_diff": comparison.max_param_abs_diff,
            "loss_abs_diff": comparison.loss_abs_diff,
            "norm_match": comparison.norm_match,
            "params_match": comparison.params_match,
            "match": comparison.match,
        },
    }


def create_app() -> FastAPI:
    """Factory used by tests / alternative runners."""
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("CTR_HOST", "0.0.0.0"),
        port=int(os.getenv("CTR_PORT", "8000")),
        workers=1,
    )
