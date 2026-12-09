#!/usr/bin/env python3
"""End-to-end API demonstration for the CTR sharded-training service.

Uses only the Python standard library, so it runs on the host with plain
``python3`` as well as inside the Compose ``demo`` service.

It exercises, against a running server:

  1. reset the preset float64 product vectors to the documented seed;
  2. an *unequal-length* pair of shards (1 sample vs 5) in which the same
     product receives exactly opposing gradient contributions across shards
     (cross-shard gradient cancellation);
  3. ``POST /train/compare`` proving the sharded bounded-staging path and the
     whole-batch reference agree on pre-clip norm and every new parameter
     within 1e-9 (K=1, i.e. only one staged row fits);
  4. the real ``POST /train/step`` commit with the same payload/counters;
  5. a failed step (unknown product id) -> whole-step rollback, followed by a
     ``/predict`` query showing the step number and click probabilities are
     still the pre-update values;
  6. a non-finite (NaN query) step -> rollback as well;
  7. a valid continuation step -> step counter advances and probabilities move,
     i.e. training resumes normally after the rollbacks;
  8. the 2e16 one-row-stage regression: huge opposing queries plus small
     residuals must keep pre-clip norm 0.4 and move product 0 to -0.25, under
     any order / sharding / staging cap, on both compare paths;
  9. a raw shard sum outside the original float32 field range must fail
     compare (HTTP 400) and roll back /train/step even when the full-batch
     float64 gradient is finite.

Usage:
    python3 demo/demo_api.py [--base-url http://127.0.0.1:8000]
    BASE_URL=http://api:8000 python3 demo/demo_api.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

SEED = 20261208
N_PRODUCTS = 6
DIM = 4

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        check.failed = True  # type: ignore[attr-defined]


check.failed = False  # type: ignore[attr-defined]


def call(base_url: str, method: str, path: str, payload=None, raw: str | None = None):
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    data = None
    if raw is not None:
        data = raw.encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif payload is not None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}
    except urllib.error.URLError as exc:
        print(f"  !! cannot reach {url}: {exc}")
        sys.exit(2)


def fmt_vec(v, width: int = 9) -> str:
    return "[" + ", ".join(f"{x:{width}.4g}" for x in v) + "]"


def build_cancellation_payload(products: list[list[float]], k: int, clip: float, lr: float):
    """Construct the unequal-shard cancellation scenario from the live preset."""
    p0 = products[0]
    # q_cancel is exactly orthogonal to P[0] on the first two coordinates:
    # P[0][0]*P[0][1] + P[0][1]*(-P[0][0]) == 0 in float64.
    q_cancel = [0.0] * DIM
    q_cancel[0] = p0[1]
    q_cancel[1] = -p0[0]

    shard_small = [
        {"product_id": 0, "query": q_cancel, "label": 0},  # sigma(0)-0 = +0.5
    ]
    shard_large = [
        {"product_id": 0, "query": q_cancel, "label": 1},  # sigma(0)-1 = -0.5 (cancels)
        {"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1},
        {"product_id": 2, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
        {"product_id": 3, "query": [0.20, 0.20, 0.30, -0.15], "label": 1},
        {"product_id": 1, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
    ]
    return {
        "shards": [shard_small, shard_large],
        "lr": lr,
        "clip_threshold": clip,
        "max_staged_rows": k,
    }, q_cancel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.getenv("BASE_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()
    base = args.base_url

    print("=" * 78)
    print("CTR sharded-gradient API demo")
    print(f"base_url = {base}")
    print("scenario : unequal shards [1, 5], same product 0 with opposite gradients")
    print("=" * 78)

    # 1) health + deterministic preset ---------------------------------------
    status, health = call(base, "GET", "/health")
    print("\n[1] GET /health ->", status, health)
    check("health ok", status == 200 and health.get("status") == "ok",
          f"dtype={health.get('dtype')} device={health.get('device')} step={health.get('step')}")

    status, reset = call(base, "POST", "/state/reset",
                         {"seed": SEED, "n_products": N_PRODUCTS, "dim": DIM, "scale": 0.5})
    print("[2] POST /state/reset ->", status,
          {k: reset.get(k) for k in ("ok", "step", "seed", "n_products", "dim")})
    check("reset to documented preset", status == 200 and reset.get("step") == 0
          and len(reset.get("products", [])) == N_PRODUCTS)
    products = reset["products"]
    p0_norm = math.sqrt(sum(x * x for x in products[0]))
    print(f"    preset P[0] = {fmt_vec(products[0])}  ||P[0]||2 = {p0_norm:.6f}")

    payload, q_cancel = build_cancellation_payload(products, k=1, clip=0.05, lr=0.1)
    print(f"\n[3] Cancellation payload: shard lengths = {[len(s) for s in payload['shards']]}")
    print(f"    q_cancel    = {fmt_vec(q_cancel)}  (P[0].q = "
          f"{products[0][0]*q_cancel[0] + products[0][1]*q_cancel[1]:.3e}, logit ~ 0)")
    c_plus = [0.5 * x for x in q_cancel]
    c_minus = [-0.5 * x for x in q_cancel]
    cancel_sum = [a + b for a, b in zip(c_plus, c_minus)]
    print(f"    shard-1 pid0 raw contribution (+0.5 q) = {fmt_vec(c_plus)}")
    print(f"    shard-2 pid0 raw contribution (-0.5 q) = {fmt_vec(c_minus)}")
    print(f"    their sum (before the global 1/M mean) = {fmt_vec(cancel_sum)}")
    check("cross-shard contributions are exactly opposite",
          max(abs(x) for x in cancel_sum) == 0.0, "sum vector is exactly zero in float64")

    # 4) Two-path equivalence ------------------------------------------------
    print("\n[4] POST /train/compare  (whole-batch reference vs sharded K=1 staging)")
    status, cmp_body = call(base, "POST", "/train/compare", payload)
    ref, sh, comp = {}, {}, {}
    check("compare HTTP 200", status == 200 and cmp_body.get("ok") is True, f"status={status}")
    if status == 200:
        comp = cmp_body["comparison"]
        ref = cmp_body["reference_whole_batch"]
        sh = cmp_body["sharded_bounded_staging"]
        print(f"    tolerance              = {comp['tolerance']:.0e}")
        print(f"    pre-clip norm reference= {ref['grad_norm_before_clip']:.15f}")
        print(f"    pre-clip norm sharded  = {sh['grad_norm_before_clip']:.15f}")
        print(f"    |Δnorm|               = {comp['norm_abs_diff']:.3e}")
        print(f"    max |ΔP_new| element   = {comp['max_param_abs_diff']:.3e}")
        print(f"    |Δloss|                = {comp['loss_abs_diff']:.3e}")
        print(f"    clip coef (threshold=0.05) = {sh['clip_coef']:.6f} "
              f"(clip_applied={sh['clip_applied']})")
        print(f"    peak staged rows       = {sh['peak_staged_rows']} (cap K=1)")
        print(f"    sample reads           = {sh['sample_reads']} "
              f"(samples={cmp_body['request']['num_samples']})")
        print(f"    shard sample counts    = {sh['shard_sample_counts']}")
        check("pre-clip norm within 1e-9", comp["norm_match"],
              f"|Δnorm|={comp['norm_abs_diff']:.3e}")
        check("new parameters within 1e-9 elementwise", comp["params_match"],
              f"max|ΔP|={comp['max_param_abs_diff']:.3e}")
        check("overall two-path match", comp["match"])
        check("K=1 staging never exceeds cap", sh["peak_staged_rows"] == 1)
        check("read counter equals total samples", sh["sample_reads"] == 6)
        # Cancellation visible inside the API's per-shard breakdown.
        pa = sh["shard_partials_raw"][0]["0"]
        pb = sh["shard_partials_raw"][1]["0"]
        psum = [a + b for a, b in zip(pa, pb)]
        pid0_merged_norm = math.sqrt(sum(x * x for x in sh["merged_gradients"]["0"]))
        check("API shard breakdown shows pid-0 cancellation",
              max(abs(x) for x in psum) < 1e-15 and pid0_merged_norm < 1e-12,
              f"||merged G_0||={pid0_merged_norm:.3e}")

    # 5) Real committed step with the same payload ---------------------------
    print("\n[5] POST /train/step  (commit the sharded K=1 step)")
    status, step1 = call(base, "POST", "/train/step", payload)
    check("step committed", status == 200 and step1.get("committed") is True
          and step1.get("rolled_back") is False,
          f"step {step1.get('step_before')} -> {step1.get('step')}")
    if step1.get("ok"):
        print(f"    grad_norm_before_clip = {step1['grad_norm_before_clip']:.15f}")
        print(f"    clip_coef             = {step1['clip_coef']:.6f}")
        print(f"    peak_staged_rows      = {step1['peak_staged_rows']}")
        print(f"    sample_reads          = {step1['sample_reads']}")
        print(f"    loss (mean BCE, pre)  = {step1['loss_before_update']:.15f}")
        check("step metrics match compare path",
              abs(step1["grad_norm_before_clip"] - ref["grad_norm_before_clip"]) < 1e-12)

    # 6) Rollback on unknown product id --------------------------------------
    probe = [{"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1}]
    status, pred_pre = call(base, "POST", "/predict", {"samples": probe})
    pre_probs = pred_pre.get("probabilities")
    print(f"\n[6] Pre-failure /predict (pid=1 filler): step={pred_pre.get('step')} "
          f"p={pre_probs}")
    check("predict before failure at step 1", status == 200 and pred_pre.get("step") == 1)

    bad_pid = {
        "shards": [
            [{"product_id": 0, "query": q_cancel, "label": 0}],
            [{"product_id": 99, "query": [0.1, 0.2, 0.3, 0.4], "label": 0}],
        ],
        "lr": 0.1, "clip_threshold": 1.0, "max_staged_rows": 2,
    }
    status, bad1 = call(base, "POST", "/train/step", bad_pid)
    print(f"    bad-pid step -> HTTP {status}, ok={bad1.get('ok')}, "
          f"rolled_back={bad1.get('rolled_back')}, error={bad1.get('error', {}).get('message')}")
    check("unknown product triggers rolled-back step",
          status == 200 and bad1.get("ok") is False and bad1.get("rolled_back") is True
          and "out of range" in bad1.get("error", {}).get("message", ""))

    status, pred_after_bad = call(base, "POST", "/predict", {"samples": probe})
    print(f"    /predict after rollback: step={pred_after_bad.get('step')} p={pred_after_bad.get('probabilities')}")
    check("step number unchanged after rollback", pred_after_bad.get("step") == pred_pre.get("step") == 1)
    check("click probability is still the pre-update result",
          pred_after_bad.get("probabilities") == pre_probs)

    # 7) Rollback on non-finite (NaN) query ----------------------------------
    nan_raw = (
        '{"shards":[[{"product_id":1,"query":[0.1,NaN,0.3,0.4],"label":1}]],'
        '"lr":0.1,"clip_threshold":1.0,"max_staged_rows":1}'
    )
    status, bad2 = call(base, "POST", "/train/step", raw=nan_raw)
    print(f"\n[7] NaN-query step -> HTTP {status}, ok={bad2.get('ok')}, "
          f"rolled_back={bad2.get('rolled_back')}, error={bad2.get('error', {}).get('message')}")
    check("non-finite input triggers rollback",
          bad2.get("ok") is False and bad2.get("rolled_back") is True
          and "non-finite" in bad2.get("error", {}).get("message", ""))
    status, state_now = call(base, "GET", "/state")
    check("state step still 1 after both failed steps", state_now.get("step") == 1,
          f"step={state_now.get('step')}")

    # 8) Continue training successfully after rollbacks ----------------------
    cont_payload = {
        "shards": [
            [
                {"product_id": 1, "query": [0.35, -0.25, 0.15, 0.10], "label": 1},
                {"product_id": 2, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
            ],
            [
                {"product_id": 3, "query": [0.20, 0.20, 0.30, -0.15], "label": 1},
                {"product_id": 1, "query": [-0.10, 0.40, -0.20, 0.05], "label": 0},
                {"product_id": 4, "query": [0.05, -0.05, 0.10, 0.02], "label": 1},
            ],
        ],
        "lr": 0.05,
        "clip_threshold": 0.2,
        "max_staged_rows": 2,
    }
    print("\n[8] Continuation step after rollbacks (K=2, lr=0.05, clip=0.2)")
    status, step2 = call(base, "POST", "/train/step", cont_payload)
    check("continuation step committed",
          status == 200 and step2.get("committed") is True and step2.get("step") == 2,
          f"step {step2.get('step_before')} -> {step2.get('step')}")
    if step2.get("ok"):
        print(f"    grad_norm_before_clip = {step2['grad_norm_before_clip']:.15f}")
        print(f"    clip_coef             = {step2['clip_coef']:.6f} "
              f"(applied={step2['clip_applied']})")
        print(f"    peak_staged_rows       = {step2['peak_staged_rows']} (cap 2)")
        print(f"    sample_reads          = {step2['sample_reads']}")
        check("continuation peak rows == min(distinct, cap) == 2",
              step2["peak_staged_rows"] == 2)
        check("continuation read count == 5", step2["sample_reads"] == 5)

    status, pred_final = call(base, "POST", "/predict", {"samples": probe})
    print(f"    /predict probe now: step={pred_final.get('step')} p={pred_final.get('probabilities')}")
    check("training resumed: step advanced to 2", pred_final.get("step") == 2)
    check("training resumed: click probability moved after the valid step",
          pred_final.get("probabilities") != pre_probs)

    # 9) 2e16 regression: one-row stage must not swallow the small residual ----
    print("\n[9] 2e16 regression: zero 1-D vectors, one-row staging cap")
    huge = {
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
        "max_staged_rows": 1,
    }
    status, huge_cmp = call(base, "POST", "/train/compare", huge)
    check("2e16 compare HTTP 200", status == 200 and huge_cmp.get("ok") is True,
          f"status={status}")
    if status == 200:
        hcomp = huge_cmp["comparison"]
        href = huge_cmp["reference_whole_batch"]
        hsh = huge_cmp["sharded_bounded_staging"]
        print(f"    pre-clip norm ref={href['grad_norm_before_clip']!r} "
              f"sharded={hsh['grad_norm_before_clip']!r}")
        print(f"    product 0 new value ref={href['products_after'][0][0]!r} "
              f"sharded={hsh['products_after'][0][0]!r}")
        check("both paths pre-clip norm == 0.4 (|err| <= 1e-9)",
              abs(href["grad_norm_before_clip"] - 0.4) <= 1e-9
              and abs(hsh["grad_norm_before_clip"] - 0.4) <= 1e-9)
        check("both paths product 0 new value == -0.25 (|err| <= 1e-9)",
              abs(href["products_after"][0][0] + 0.25) <= 1e-9
              and abs(hsh["products_after"][0][0] + 0.25) <= 1e-9)
        check("2e16 two-path match within 1e-9", hcomp["match"] is True
              and hcomp["norm_abs_diff"] <= 1e-9 and hcomp["max_param_abs_diff"] <= 1e-9)
        check("peak staged rows == 1", hsh["peak_staged_rows"] == 1)

    # Reorder into a single reversed shard: numbers must be unchanged.
    flat_huge = [s for shard in huge["shards"] for s in shard]
    reordered = dict(huge, shards=[list(reversed(flat_huge))], max_staged_rows=1)
    status, re_cmp = call(base, "POST", "/train/compare", reordered)
    check("reordered single shard still norm 0.4 / P0 -0.25",
          status == 200 and re_cmp.get("comparison", {}).get("match") is True
          and abs(re_cmp["sharded_bounded_staging"]["grad_norm_before_clip"] - 0.4) <= 1e-9
          and abs(re_cmp["sharded_bounded_staging"]["products_after"][0][0] + 0.25) <= 1e-9)

    # 10) Field-range guard: overflowing raw shard sum fails both paths --------
    print("\n[10] Raw sum beyond the original float32 field range")
    overflow = {
        "shards": [
            [{"product_id": 0, "query": [1e39, 0.0, 0.0, 0.0], "label": 0}],
            [{"product_id": 0, "query": [1e39, 0.0, 0.0, 0.0], "label": 1}],
        ],
        "lr": 1.0,
        "clip_threshold": 0.25,
        "max_staged_rows": 1,
    }
    status, ov_cmp = call(base, "POST", "/train/compare", overflow)
    print(f"    compare overflow -> HTTP {status}, error="
          f"{ov_cmp.get('error', {}).get('message', '')[:80]}")
    check("compare returns a computation error (400) on field overflow",
          status == 400 and ov_cmp.get("ok") is False
          and "field range" in ov_cmp.get("error", {}).get("message", ""))

    pre_state = call(base, "GET", "/state")[1]
    pre_probe = call(base, "POST", "/predict",
                     {"samples": [{"product_id": 1,
                                   "query": [0.35, -0.25, 0.15, 0.10], "label": 1}]})[1]
    status, ov_step = call(base, "POST", "/train/step", overflow)
    print(f"    step overflow -> HTTP {status}, rolled_back={ov_step.get('rolled_back')}, "
          f"error={ov_step.get('error', {}).get('message', '')[:80]}")
    post_state = call(base, "GET", "/state")[1]
    post_probe = call(base, "POST", "/predict",
                      {"samples": [{"product_id": 1,
                                    "query": [0.35, -0.25, 0.15, 0.10], "label": 1}]})[1]
    check("overflow step rolls back", status == 200 and ov_step.get("rolled_back") is True
          and ov_step.get("committed") is False
          and "field range" in ov_step.get("error", {}).get("message", ""))
    check("rollback keeps step number, vectors and predictions",
          post_state.get("step") == pre_state.get("step")
          and post_state.get("products") == pre_state.get("products")
          and post_probe.get("probabilities") == pre_probe.get("probabilities")
          and post_probe.get("logits") == pre_probe.get("logits"))

    # Summary ----------------------------------------------------------------
    print("\n" + "=" * 78)
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    total = len(CHECKS)
    print(f"Demo checks: {passed}/{total} passed")
    if getattr(check, "failed", False):
        print("DEMO RESULT: FAILURE")
        for name, ok, detail in CHECKS:
            if not ok:
                print(f"  - FAILED: {name} ({detail})")
        return 1
    print("DEMO RESULT: ALL CHECKS PASSED")
    print("Key evidence:")
    print("  * unequal shards [1,5] cancel exactly for product 0 across shards;")
    print(f"  * two-path |delta norm|={comp['norm_abs_diff']:.2e}, "
          f"max|delta P|={comp['max_param_abs_diff']:.2e} (requirement <= 1e-9);")
    print("  * K=1 staging completes the full step and reports peak rows = 1;")
    print("  * 2e16 opposing queries with small residuals: norm 0.4, P0 -> -0.25 "
          "on both paths, invariant to order/sharding/cap;")
    print("  * raw shard sums beyond float32 range: compare errors, step rolls back;")
    print("  * failed steps roll back; query step/probabilities stay pre-update;")
    print("  * a later valid step commits and training continues.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
