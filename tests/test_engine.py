"""Unit tests for the float64 engine: equivalence, bounded staging,
cancellation, clipping, read counting and failure detection."""

from __future__ import annotations

import math

import pytest
import torch

from app.engine import (
    TOLERANCE,
    BoundedStagedMerger,
    SampleRecord,
    StepComputationError,
    compare_paths,
    make_preset_products,
    reference_whole_batch,
    run_sharded_step,
)


def cancellation_shards(products: torch.Tensor):
    """Unequal shards [1, 5] with an exact cross-shard pid-0 cancellation."""
    dim = products.shape[1]
    p0 = [float(v) for v in products[0]]
    q_cancel = [0.0] * dim
    q_cancel[0], q_cancel[1] = p0[1], -p0[0]  # dot(P[0], q) == 0 exactly

    shard_small = [SampleRecord(0, q_cancel, 0)]
    q1 = [0.35, -0.25, 0.15, 0.10]
    q2 = [-0.10, 0.40, -0.20, 0.05]
    q3 = [0.20, 0.20, 0.30, -0.15]
    shard_large = [
        SampleRecord(0, q_cancel, 1),
        SampleRecord(1, q1[:dim], 1),
        SampleRecord(2, q2[:dim], 0),
        SampleRecord(3, q3[:dim], 1),
        SampleRecord(1, q2[:dim], 0),
    ]
    shards = [shard_small, shard_large]
    flat = [s for shard in shards for s in shard]
    return shards, flat, q_cancel


@pytest.fixture
def products():
    return make_preset_products(6, 4, seed=20261208, scale=0.5)


def test_preset_is_float64_cpu(products):
    assert products.dtype == torch.float64
    assert products.device.type == "cpu"
    assert products.shape == (6, 4)


def test_cancellation_zeroes_shared_product(products):
    shards, flat, _ = cancellation_shards(products)
    report = run_sharded_step(products, shards, lr=0.1, clip_threshold=1.0, max_staged_rows=1)
    pid0_grad = report.merged_gradients[0]
    assert float(torch.linalg.vector_norm(pid0_grad)) == pytest.approx(0.0, abs=1e-12)
    # The two canceling raw contributions are exactly opposite.
    partial_a = report.shard_partials_raw[0][0]
    partial_b = report.shard_partials_raw[1][0]
    assert torch.allclose(partial_a + partial_b, torch.zeros(4, dtype=torch.float64), atol=1e-15)


@pytest.mark.parametrize("cap", [1, 2, 3, 4, 8, 64])
def test_two_paths_match_within_1e_9(products, cap):
    shards, flat, _ = cancellation_shards(products)
    ref, sharded, cmp = compare_paths(
        products, flat, shards, lr=0.1, clip_threshold=0.05, max_staged_rows=cap
    )
    assert cmp.norm_abs_diff <= TOLERANCE
    assert cmp.max_param_abs_diff <= TOLERANCE
    assert cmp.match
    # And much tighter in practice.
    assert cmp.max_param_abs_diff < 1e-12
    assert cmp.norm_abs_diff < 1e-12
    assert ref.products_after.dtype == torch.float64
    assert sharded.result.products_after.dtype == torch.float64


def test_cap_one_still_completes_and_reports_peak_one(products):
    shards, flat, _ = cancellation_shards(products)
    report = run_sharded_step(products, shards, lr=0.1, clip_threshold=1.0, max_staged_rows=1)
    assert report.peak_staged_rows == 1
    assert report.sample_reads == 6
    assert report.num_samples == 6
    assert report.shard_sample_counts == [1, 5]
    assert len(report.result.click_probs_before) == 6
    assert report.flush_count >= 1


def test_peak_rows_tracks_distinct_products(products):
    shards, _, _ = cancellation_shards(products)
    report = run_sharded_step(products, shards, lr=0.1, clip_threshold=1.0, max_staged_rows=64)
    # Distinct products seen: {0,1,2,3} -> stage never flushes, peak == 4.
    assert report.peak_staged_rows == 4
    assert report.flush_count == 1  # only the final flush


def test_merger_capacity_one_merges_correctly():
    dim = 2
    merger = BoundedStagedMerger(max_rows=1, dim=dim)
    c0a = torch.tensor([1.0, 0.0], dtype=torch.float64)
    c1 = torch.tensor([0.0, 2.0], dtype=torch.float64)
    c0b = torch.tensor([-0.5, 0.5], dtype=torch.float64)
    merger.add(0, c0a)
    merger.add(1, c1)       # stage full -> overflow flush of pid 0 (#1)
    merger.add(0, c0b)      # stage full again -> overflow flush of pid 1 (#2)
    merged = merger.finalize()  # residual stage flush (#3)
    assert merger.peak_rows == 1
    assert merger.flush_count == 3
    assert torch.allclose(merged[0], torch.tensor([0.5, 0.5], dtype=torch.float64))
    assert torch.allclose(merged[1], torch.tensor([0.0, 2.0], dtype=torch.float64))


def test_global_clipping_is_applied_once(products):
    shards, flat, _ = cancellation_shards(products)
    raw = reference_whole_batch(products, flat, lr=0.1, clip_threshold=100.0)
    clipped = reference_whole_batch(products, flat, lr=0.1, clip_threshold=0.01)
    assert raw.clip_applied is False
    assert clipped.clip_applied is True
    assert clipped.grad_norm_after_clip == pytest.approx(0.01, abs=1e-15)
    assert clipped.clip_coef == pytest.approx(0.01 / raw.grad_norm_before_clip, rel=1e-12)
    # SGD uses the clipped gradient.
    expected = products - 0.1 * clipped.clipped_grad
    assert torch.allclose(clipped.products_after, expected, atol=1e-15)


def test_sgd_updates_only_seen_products():
    # Minimal non-cancelling dataset: only products 0 and 1 appear.
    products = make_preset_products(3, 2, seed=11, scale=1.0)
    shards = [[
        SampleRecord(0, [1.0, 0.0], 1),
        SampleRecord(1, [0.0, 1.0], 0),
        SampleRecord(0, [0.5, 0.5], 0),
    ]]
    flat = shards[0]
    result = reference_whole_batch(products, flat, lr=0.1, clip_threshold=100.0)
    assert torch.equal(result.products_after[2], products[2])  # unseen product untouched
    assert not torch.equal(result.products_after[0], products[0])
    assert not torch.equal(result.products_after[1], products[1])


def test_cancelled_product_row_is_not_updated(products):
    # In the cancellation scenario pid 0's merged gradient is exactly zero,
    # so its vector must remain unchanged even though it was "seen".
    shards, flat, _ = cancellation_shards(products)
    result = run_sharded_step(products, shards, lr=0.5, clip_threshold=100.0, max_staged_rows=1)
    assert torch.equal(result.result.products_after[0], products[0])
    for pid in (1, 2, 3):
        assert not torch.equal(result.result.products_after[pid], products[pid])


def test_non_finite_query_raises(products):
    bad = [SampleRecord(0, [1.0, float("nan"), 0.0, 0.0], 1)]
    with pytest.raises(StepComputationError, match="non-finite"):
        run_sharded_step(products, [bad], lr=0.1, clip_threshold=1.0, max_staged_rows=2)


def test_inf_query_raises(products):
    bad = [SampleRecord(0, [float("inf"), 0.0, 0.0, 0.0], 1)]
    with pytest.raises(StepComputationError):
        reference_whole_batch(products, bad, lr=0.1, clip_threshold=1.0)


def test_bad_product_id_raises(products):
    bad = [SampleRecord(99, [0.1, 0.2, 0.3, 0.4], 1)]
    with pytest.raises(StepComputationError, match="out of range"):
        run_sharded_step(products, [bad], 0.1, 1.0, 2)


def test_dim_mismatch_raises(products):
    bad = [SampleRecord(0, [0.1, 0.2], 1)]  # dim 2 vs preset dim 4
    with pytest.raises(StepComputationError, match="dimension"):
        run_sharded_step(products, [bad], 0.1, 1.0, 2)


def test_empty_step_raises(products):
    with pytest.raises(StepComputationError):
        run_sharded_step(products, [[], []], 0.1, 1.0, 2)
    with pytest.raises(StepComputationError):
        reference_whole_batch(products, [], 0.1, 1.0)


@pytest.mark.parametrize("lr,clip,k", [(0.0, 1.0, 1), (-0.1, 1.0, 1), (0.1, 0.0, 1),
                                       (0.1, -1.0, 1), (0.1, 1.0, 0), (0.1, 1.0, -2)])
def test_bad_hyperparameters_raise(products, lr, clip, k):
    shards, _, _ = cancellation_shards(products)
    with pytest.raises(StepComputationError):
        run_sharded_step(products, shards, lr, clip, k)


def test_linearity_of_mean_denominator(products):
    """Doubling every sample doubles raw sums but the mean gradient is stable."""
    shards, flat, _ = cancellation_shards(products)
    base = run_sharded_step(products, shards, 0.1, 100.0, 8)
    doubled = [list(shard) + list(shard) for shard in shards]
    doubled_report = run_sharded_step(products, doubled, 0.1, 100.0, 8)
    assert doubled_report.num_samples == 12
    assert doubled_report.sample_reads == 12
    assert math.isclose(
        base.result.grad_norm_before_clip,
        doubled_report.result.grad_norm_before_clip,
        rel_tol=1e-12,
        abs_tol=1e-14,
    )
