"""API tests: endpoints, alias tolerance, equivalence endpoint, atomic
rollback on bad id / non-finite input, and continued training after rollback."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.engine import DTYPE
from app.state import state
import torch


SEED = 20261208
N, D = 6, 4


def force_zero_products(n_products: int = 2, dim: int = 1) -> None:
    """Put the exact zero-vector scenario in place (reset forbids scale=0)."""
    state.reset(seed=SEED, n_products=n_products, dim=dim)
    state.products = torch.zeros((n_products, dim), dtype=DTYPE)


def cancel_payload(k=1, clip=1.0, lr=0.1):
    """Build the unequal-length cancellation request as plain JSON-safe data.

    The orthogonal query is derived from the preset matrix returned by /state
    so the cancellation pair has logit exactly 0.
    """
    products = state.products.tolist()
    p0 = products[0]
    q_cancel = [0.0] * D
    q_cancel[0], q_cancel[1] = p0[1], -p0[0]
    return {
        "shards": [
            [{"product_id": 0, "query": q_cancel, "label": 0}],
            [
                {"product_id": 0, "query": q_cancel, "label": 1},
                {"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1},
                {"product_id": 2, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
                {"product_id": 3, "query": [0.20, 0.20, 0.30, -0.15], "label": 1},
                {"product_id": 1, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
            ],
        ],
        "lr": lr,
        "clip_threshold": clip,
        "max_staged_rows": k,
    }


@pytest.fixture()
def client():
    state.reset(seed=SEED, n_products=N, dim=D, scale=0.5)
    with TestClient(app) as c:
        yield c
    state.reset(seed=SEED, n_products=N, dim=D, scale=0.5)


def test_health_and_root(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["dtype"] == "float64"
    assert body["step"] == 0
    assert client.get("/").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_state_reset_and_vectors(client):
    r = client.get("/state")
    assert r.status_code == 200
    body = r.json()
    assert body["step"] == 0
    assert body["n_products"] == N and body["dim"] == D
    assert len(body["products"]) == N and len(body["products"][0]) == D

    r = client.post("/state/reset", json={"seed": 7, "n_products": 3, "dim": 2})
    assert r.status_code == 200
    assert r.json()["step"] == 0
    assert len(r.json()["products"]) == 3


def test_compare_endpoint_reports_1e_9_match(client):
    client.post("/state/reset", json={"seed": SEED, "n_products": N, "dim": D})
    payload = cancel_payload(k=1, clip=0.05)
    r = client.post("/train/compare", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    cmp_ = body["comparison"]
    assert cmp_["match"] is True
    assert cmp_["norm_abs_diff"] <= 1e-9
    assert cmp_["max_param_abs_diff"] <= 1e-9
    assert cmp_["norm_match"] and cmp_["params_match"]
    # Counters come from the sharded path.
    sh = body["sharded_bounded_staging"]
    assert sh["peak_staged_rows"] == 1
    assert sh["sample_reads"] == 6
    assert sh["shard_sample_counts"] == [1, 5]
    # Compare is read-only: server step stays 0.
    assert client.get("/state").json()["step"] == 0


def test_compare_accepts_explicit_common_initial(client):
    payload = cancel_payload(k=2)
    payload["initial_products"] = [[0.1 * (i + j) for j in range(D)] for i in range(N)]
    r = client.post("/train/compare", json=payload)
    assert r.status_code == 200, r.text
    assert r.json()["comparison"]["match"] is True
    assert client.get("/state").json()["step"] == 0


def test_train_step_success_commits_and_reports(client):
    # Use a pid-1 filler sample: pid 0 is the exact-cancellation product whose
    # gradient (and vector) does not move in this scenario.
    pid1_sample = {"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1}
    before = client.post("/predict", json={"samples": [pid1_sample]})
    assert before.status_code == 200
    probs_before = before.json()["probabilities"]
    assert before.json()["step"] == 0

    r = client.post("/train/step", json=cancel_payload(k=1, clip=1.0, lr=0.1))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["committed"] is True and body["rolled_back"] is False
    assert body["step_before"] == 0 and body["step"] == 1 and body["step_after"] == 1
    assert body["num_samples"] == 6 and body["sample_reads"] == 6
    assert body["peak_staged_rows"] == 1
    assert body["shard_sample_counts"] == [1, 5]
    assert math.isfinite(body["grad_norm_before_clip"])
    assert len(body["click_probs_before"]) == 6
    assert len(body["products_after"]) == N and len(body["products_after"][0]) == D
    # Cancellation pair leaves pid 0 merged gradient at (near) zero.
    assert math.isclose(math.sqrt(sum(x * x for x in body["merged_gradients"]["0"])),
                        0.0, abs_tol=1e-12)

    state_body = client.get("/state").json()
    assert state_body["step"] == 1
    # The committed matrix is exactly what the step response echoed.
    assert state_body["products"] == body["products_after"]
    after = client.post("/predict", json={"samples": [pid1_sample]})
    assert after.json()["step"] == 1
    assert after.json()["probabilities"] != probs_before  # params changed


def test_rollback_on_bad_product_then_predict_stale(client):
    client.post("/state/reset", json={"seed": SEED, "n_products": N, "dim": D})
    samples = [{"product_id": 0, "query": [0.1, 0.2, 0.3, 0.4], "label": 1}]
    pre = client.post("/predict", json={"samples": samples}).json()
    pre_probs = pre["probabilities"]
    assert pre["step"] == 0

    bad = {
        "shards": [samples, [{"product_id": 99, "query": [0.1] * D, "label": 0}]],
        "lr": 0.1,
        "clip_threshold": 1.0,
        "max_staged_rows": 2,
    }
    r = client.post("/train/step", json=bad)
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["rolled_back"] is True and body["committed"] is False
    assert body["step"] == 0 and body["step_after"] is None
    assert "out of range" in body["error"]["message"]

    # Step number and click probabilities are still the pre-update results.
    state_body = client.get("/state").json()
    assert state_body["step"] == 0
    post = client.post("/predict", json={"samples": samples}).json()
    assert post["step"] == 0
    assert post["probabilities"] == pre_probs
    assert post["logits"] == pre["logits"]


def test_rollback_on_nonfinite_query(client):
    client.post("/state/reset", json={"seed": SEED, "n_products": N, "dim": D})
    # httpx refuses to serialize NaN, so send the non-standard JSON NaN token
    # over the wire exactly like a raw HTTP client (and the demo/curl might).
    raw_body = (
        '{"shards":[[{"product_id":0,"query":[0.1,NaN,0.3,0.4],"label":1}]],'
        '"lr":0.1,"clip_threshold":1.0,"max_staged_rows":1}'
    )
    r = client.post(
        "/train/step",
        content=raw_body,
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False and body["rolled_back"] is True
    assert "non-finite" in body["error"]["message"]
    assert client.get("/state").json()["step"] == 0


def test_rollback_then_continue_training(client):
    client.post("/state/reset", json={"seed": SEED, "n_products": N, "dim": D})
    good = cancel_payload(k=1)
    r1 = client.post("/train/step", json=good)
    assert r1.json()["step"] == 1

    bad = {"shards": [[{"product_id": 7, "query": [0.0] * D, "label": 0}]],
           "lr": 0.1, "clip_threshold": 1.0, "max_staged_rows": 1}
    r_bad = client.post("/train/step", json=bad)
    assert r_bad.json()["rolled_back"] is True
    assert client.get("/state").json()["step"] == 1

    r2 = client.post("/train/step", json=cancel_payload(k=2, clip=0.2))
    assert r2.status_code == 200, r2.text
    body2 = r2.json()
    assert body2["ok"] is True and body2["step"] == 2
    assert body2["peak_staged_rows"] == 2
    assert client.get("/state").json()["step"] == 2


def test_camel_case_aliases_accepted(client):
    payload = cancel_payload(k=1)
    aliased = {
        "sampleShards": [
            [{"productId": 0, "queryVector": payload["shards"][0][0]["query"], "clicked": 0}],
            [{"productId": s["product_id"], "q": s["query"], "y": s["label"]}
             for s in payload["shards"][1]],
        ],
        "learningRate": 0.05,
        "clipNorm": 0.5,
        "maxStagedRows": 1,
    }
    r = client.post("/train/step", json=aliased)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["lr"] == 0.05
    assert body["clip_threshold"] == 0.5
    assert body["max_staged_rows"] == 1


def test_validation_errors_return_422(client):
    # Structurally valid request but every shard empty -> engine-level failure,
    # which is rolled back and reported as a 200 operation result.
    r_empty = client.post("/train/step", json={"shards": [], "lr": 0.1,
                                               "clip_threshold": 1.0, "max_staged_rows": 1})
    assert r_empty.status_code == 200
    empty_body = r_empty.json()
    assert empty_body["ok"] is False and empty_body["rolled_back"] is True

    # Missing required fields -> FastAPI/Pydantic 422 before any state change.
    r_missing = client.post("/train/step", json={"shards": [], "lr": 0.1})
    assert r_missing.status_code == 422
    r_bad_k = client.post("/train/step", json={"shards": [[{"product_id": 0, "query": [1] * D,
                                                            "label": 0}]],
                                               "lr": 0.1, "clip_threshold": 1.0,
                                               "max_staged_rows": 0})
    assert r_bad_k.status_code == 422
    r_bad_label = client.post("/train/step", json={"shards": [[{"product_id": 0,
                                                                "query": [1] * D, "label": 2}]],
                                                   "lr": 0.1, "clip_threshold": 1.0,
                                                   "max_staged_rows": 1})
    assert r_bad_label.status_code == 422
    assert client.get("/state").json()["step"] == 0


def test_query_alias_route_works(client):
    samples = [{"product_id": 0, "query": [0.1, 0.2, 0.3, 0.4], "label": 1}]
    r1 = client.post("/predict", json={"samples": samples})
    r2 = client.post("/query", json={"items": samples})
    assert r1.status_code == r2.status_code == 200
    assert r1.json()["probabilities"] == r2.json()["probabilities"]


# ---------------------------------------------------------------------------
# Regression: 2e16 samples, one-row staging cap, zero initial vectors.
# ---------------------------------------------------------------------------

def huge_payload(cap=1):
    return {
        "initial_products": [[0.0], [0.0]],
        "shards": [
            [
                {"product_id": 0, "query": [2e16], "label": 0},
                {"product_id": 1, "query": [0.0], "label": 0},
            ],
            [
                {"product_id": 0, "query": [2e16], "label": 1},
                {"product_id": 0, "query": [2.0], "label": 0},
                {"product_id": 0, "query": [2.0], "label": 0},
            ],
        ],
        "lr": 1.0,
        "clip_threshold": 0.25,
        "max_staged_rows": cap,
    }


def test_compare_then_step_huge_samples_cap_one(client):
    # Exact zero initial vectors (the reset schema forbids scale=0).
    force_zero_products()
    payload = huge_payload(cap=1)

    # The search team checks /train/compare before sending /train/step.
    r = client.post("/train/compare", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["comparison"]["match"] is True
    assert body["comparison"]["norm_abs_diff"] <= 1e-9
    assert body["comparison"]["max_param_abs_diff"] <= 1e-9
    for path in ("reference_whole_batch", "sharded_bounded_staging"):
        assert math.isclose(body[path]["grad_norm_before_clip"], 0.4, abs_tol=1e-9)
        assert math.isclose(body[path]["products_after"][0][0], -0.25, abs_tol=1e-9)
    sh = body["sharded_bounded_staging"]
    assert sh["peak_staged_rows"] == 1 and sh["sample_reads"] == 5
    # Compare is read-only.
    assert client.get("/state").json()["step"] == 0

    probe = {"samples": [{"product_id": 0, "query": [1.0], "label": 0}]}
    pre = client.post("/predict", json=probe).json()
    assert pre["step"] == 0 and pre["logits"] == [0.0]

    r = client.post("/train/step", json=payload)
    assert r.status_code == 200, r.text
    step_body = r.json()
    assert step_body["ok"] is True and step_body["committed"] is True
    assert step_body["peak_staged_rows"] == 1
    assert math.isclose(step_body["grad_norm_before_clip"], 0.4, abs_tol=1e-9)
    assert math.isclose(step_body["products_after"][0][0], -0.25, abs_tol=1e-9)
    assert step_body["products_after"][1] == [0.0]

    state_body = client.get("/state").json()
    assert state_body["step"] == 1
    assert math.isclose(state_body["products"][0][0], -0.25, abs_tol=1e-15)
    post = client.post("/predict", json=probe).json()
    assert post["step"] == 1 and post["logits"] == [-0.25]
    assert post["probabilities"] != pre["probabilities"]


def test_huge_samples_equivalent_under_cap_two_and_reordering(client):
    force_zero_products()
    base = huge_payload(cap=2)
    r = client.post("/train/compare", json=base)
    assert r.status_code == 200 and r.json()["comparison"]["match"] is True
    assert math.isclose(
        r.json()["sharded_bounded_staging"]["grad_norm_before_clip"], 0.4, abs_tol=1e-9
    )
    # Flattened into a single shard keeps the same numbers with a one-row stage.
    flat = [s for shard in base["shards"] for s in shard]
    reordered = dict(base, shards=[list(reversed(flat))], max_staged_rows=1)
    r2 = client.post("/train/compare", json=reordered)
    assert r2.status_code == 200, r2.text
    body = r2.json()
    assert body["comparison"]["match"] is True
    assert math.isclose(
        body["sharded_bounded_staging"]["grad_norm_before_clip"], 0.4, abs_tol=1e-9
    )
    assert math.isclose(
        body["sharded_bounded_staging"]["products_after"][0][0], -0.25, abs_tol=1e-9
    )


def test_overflow_compare_errors_and_step_rolls_back_keeping_state(client):
    force_zero_products()
    overflow = {
        "shards": [
            [{"product_id": 0, "query": [1e39], "label": 0}],
            [{"product_id": 0, "query": [1e39], "label": 1}],
        ],
        "lr": 1.0,
        "clip_threshold": 0.25,
        "max_staged_rows": 1,
    }
    # Compare must surface a computation error (HTTP 400), not a false match.
    r_cmp = client.post("/train/compare", json=overflow)
    assert r_cmp.status_code == 400
    cmp_body = r_cmp.json()
    assert cmp_body["ok"] is False
    assert "field range" in cmp_body["error"]["message"]
    assert client.get("/state").json()["step"] == 0

    probe = {"samples": [{"product_id": 0, "query": [1.0], "label": 0}]}
    pre = client.post("/predict", json=probe).json()
    pre_state = client.get("/state").json()

    r = client.post("/train/step", json=overflow)
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["rolled_back"] is True and body["committed"] is False
    assert body["step"] == 0 and body["step_after"] is None
    assert "field range" in body["error"]["message"]

    # Step number, vectors and predictions all keep their pre-step values.
    post_state = client.get("/state").json()
    assert post_state["step"] == pre_state["step"]
    assert post_state["products"] == pre_state["products"]
    post = client.post("/predict", json=probe).json()
    assert post["step"] == 0
    assert post["probabilities"] == pre["probabilities"]
    assert post["logits"] == pre["logits"]
