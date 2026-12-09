#!/usr/bin/env python3
"""Offline numerical check: whole-batch reference vs sharded bounded-staging.

Runs several scenarios (including the unequal-length cancellation demo with
``max_staged_rows=1``) from identical float64 initial matrices and verifies
that the pre-clip norms and every new parameter agree within 1e-9.

Usage (from the repository root):

    PYTHONPATH=/tmp/ctr-pylibs python3 scripts/check_equivalence.py
    # or with the project dependencies installed:
    python3 scripts/check_equivalence.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.engine import (  # noqa: E402
    TOLERANCE,
    SampleRecord,
    compare_paths,
    make_preset_products,
    run_sharded_step,
)


def cancellation_scenario(products: torch.Tensor) -> tuple[list[list[SampleRecord]], list[SampleRecord]]:
    """Unequal shards; the same product gets exactly opposing contributions.

    Shard 1 has 1 sample (pid 0, no click) and shard 2 has 5 samples.  The two
    pid-0 samples use the same query orthogonal to P[0], so their logit is 0
    (sigmoid = 0.5) and their gradients are exactly ``+0.5 q`` and ``-0.5 q``:
    the cross-shard cancellation is exact in the merged sum.  Filler samples
    involve other products and keep the global norm non-trivial.
    """
    n_products, dim = products.shape
    p0 = [float(v) for v in products[0]]
    # q_orth is orthogonal to P[0] in the first two coordinates: dot == 0 exactly.
    q_cancel = [0.0] * dim
    q_cancel[0] = p0[1]
    q_cancel[1] = -p0[0]

    shard_small = [
        SampleRecord(product_id=0, query=q_cancel, label=0),  # +0.5 * q_cancel
    ]

    q1 = [0.35, -0.25, 0.15, 0.10][:dim] if dim >= 4 else [0.35, -0.25][:dim]
    q2 = [-0.10, 0.40, -0.20, 0.05][:dim] if dim >= 4 else [-0.10, 0.40][:dim]
    q3 = [0.20, 0.20, 0.30, -0.15][:dim] if dim >= 4 else [0.20, 0.20][:dim]

    shard_large = [
        SampleRecord(product_id=0, query=q_cancel, label=1),  # -0.5 * q_cancel (cancels)
        SampleRecord(product_id=1 % n_products, query=q1, label=1),
        SampleRecord(product_id=2 % n_products, query=q2, label=0),
        SampleRecord(product_id=3 % n_products, query=q3, label=1),
        SampleRecord(product_id=1 % n_products, query=q2, label=0),
    ]
    shards = [shard_small, shard_large]
    flat = [s for shard in shards for s in shard]
    return shards, flat


def random_scenario(seed: int, n_products: int, dim: int, n_shards: int,
                    min_len: int, max_len: int) -> tuple[torch.Tensor, list, list]:
    g = torch.Generator().manual_seed(seed)
    products = torch.randn(n_products, dim, generator=g, dtype=torch.float64) * 0.7
    rng = random.Random(seed)
    shards = []
    for _ in range(n_shards):
        length = rng.randint(min_len, max_len)
        shard = []
        for _ in range(length):
            pid = rng.randrange(n_products)
            q = [rng.uniform(-1, 1) for _ in range(dim)]
            label = rng.randint(0, 1)
            shard.append(SampleRecord(pid, q, label))
        shards.append(shard)
    flat = [s for shard in shards for s in shard]
    return products, shards, flat


def check_case(name, products, shards, flat, lr, clip, max_rows) -> bool:
    ref, sharded, cmp = compare_paths(products, flat, shards, lr, clip, max_rows)
    ok = cmp.match
    print(f"[{name}] K={max_rows} M={sharded.num_samples} "
          f"peak_rows={sharded.peak_staged_rows} reads={sharded.sample_reads} "
          f"norm_ref={ref.grad_norm_before_clip:.12f} "
          f"norm_shard={sharded.result.grad_norm_before_clip:.12f} "
          f"|dNorm|={cmp.norm_abs_diff:.3e} |dP|max={cmp.max_param_abs_diff:.3e} "
          f"coef={ref.clip_coef:.6f} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(f"    tolerance={TOLERANCE} norm_match={cmp.norm_match} params_match={cmp.params_match}")
    # Capacity invariant.
    if sharded.peak_staged_rows > max_rows:
        print(f"    FAIL: peak rows {sharded.peak_staged_rows} > cap {max_rows}")
        ok = False
    if sharded.sample_reads != sharded.num_samples:
        print(f"    FAIL: reads {sharded.sample_reads} != samples {sharded.num_samples}")
        ok = False
    if sharded.sample_reads != len(flat):
        print(f"    FAIL: reads {sharded.sample_reads} != flattened input {len(flat)}")
        ok = False
    expected_counts = [len(shard) for shard in shards]
    if sharded.shard_sample_counts != expected_counts:
        print(f"    FAIL: shard counts {sharded.shard_sample_counts} != {expected_counts}")
        ok = False
    if len(sharded.result.click_probs_before) != len(flat):
        print(f"    FAIL: probs length {len(sharded.result.click_probs_before)} != {len(flat)}")
        ok = False
    return ok


def main() -> int:
    failures = 0

    # 1) The headline cancellation scenario, K=1 (only one gradient row fits).
    products = make_preset_products(n_products=6, dim=4, seed=20261208, scale=0.5)
    shards, flat = cancellation_scenario(products)
    print("Cancellation shard lengths:", [len(s) for s in shards], "total:", len(flat))
    ref, sharded, cmp = compare_paths(products, flat, shards, lr=0.1, clip_threshold=1.0, max_staged_rows=1)
    pid0_grad = sharded.merged_gradients[0]
    pid0_norm = float(torch.linalg.vector_norm(pid0_grad))
    print(f"  merged pid-0 gradient L2 after exact cross-shard cancellation: {pid0_norm:.3e}")
    print(f"  comparison: {cmp}")
    if pid0_norm > 1e-12:
        print("  FAIL: cancellation did not zero the shared-product gradient")
        failures += 1
    if not check_case("cancellation-K1", products, shards, flat, 0.1, 1.0, 1):
        failures += 1
    if not check_case("cancellation-K2", products, shards, flat, 0.1, 0.05, 2):
        failures += 1
    if not check_case("cancellation-K16", products, shards, flat, 0.2, 0.3, 16):
        failures += 1

    # 2) Randomised unequal shards across capacities and clipping regimes.
    for case_idx, (seed, cap, clip, lr) in enumerate([
        (101, 1, 10.0, 0.05),
        (202, 2, 0.10, 0.10),
        (303, 3, 0.03, 0.25),
        (404, 7, 1.0, 0.01),
        (505, 64, 0.2, 0.5),
    ]):
        p, ss, ff = random_scenario(
            seed=seed, n_products=8, dim=5, n_shards=4 + case_idx % 3,
            min_len=1, max_len=12,
        )
        if not check_case(f"random-{case_idx}", p, ss, ff, lr, clip, cap):
            failures += 1

    # 3) float64 dtype assertion on the committed tensors.
    assert products.dtype == torch.float64
    assert sharded.result.products_after.dtype == torch.float64
    print("\nAll tensors are torch.float64 on CPU: OK")

    if failures:
        print(f"\n{failures} scenario group(s) FAILED")
        return 1
    print(f"\nAll equivalence checks passed (tolerance {TOLERANCE:.0e}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
