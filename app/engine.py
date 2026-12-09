"""Core training math for the product-search CTR single-step API.

Conventions (fixed by the task):

* The whole step is computed in ``torch.float64`` on CPU, from the same initial
  product matrix for the whole-batch reference and the sharded path.  The
  original streaming/staging store used a narrower field
  (:data:`RAW_FIELD_DTYPE`, ``torch.float32``); its finite range is still the
  validity contract for a *shard's raw (un-averaged) per-product sums*.
* Sample ``i``: product id ``pid``, query vector ``q`` and click label ``y``
  in ``{0, 1}``.  The logit is ``z = P[pid] . q``.
* The loss is binary cross-entropy with logits, averaged over **all samples
  of the full step** (every shard concatenated), i.e.
  ``L = (1/M) * sum_i BCE(z_i, y_i)``.
* Per-product gradient rows are merged **first**
  ``G_j = (1/M) * sum_{i: pid_i=j} (sigmoid(z_i) - y_i) * q_i``,
  then one global L2 norm is taken over the whole product matrix and global
  norm clipping is applied, then a single SGD update
  ``P <- P - lr * clip(G)``.

Numerical-stability notes (the 2e16 / one-row-stage regression):

* Naive streaming addition loses small contributions next to huge ones
  (``1e16 + 1 == 1e16`` even in float64).  With a one-row stage the opposing
  ``+1e16`` / ``-1e16`` contributions were merged *before* the small residual
  terms were added, so they were swallowed, the step reported success and the
  product vector never moved.  Every per-product running sum therefore uses
  Neumaier compensated summation (:class:`CompensatedSum`); the result is
  independent of sample order, sharding and the staging-row cap.
* If a shard's raw per-product sum is outside the original float32 field's
  finite range, the step cannot be represented by that field and fails with
  :class:`StepComputationError` -- even when the full-batch float64 gradient
  would be finite (e.g. two shards cancel).  The API turns this into a
  computation error on compare and a rolled-back step on train.

The sharded path streams sample records through :class:`CountingSampleReader`
and merges contributions with :class:`BoundedStagedMerger`, whose staging
table can hold at most ``max_staged_rows`` product rows.  Capacity 1 is
supported: a full stage is flushed into the merged accumulator before the
new row is staged, so the final per-product merge is identical to the
unbounded / whole-batch result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import torch
import torch.nn.functional as F

DTYPE = torch.float64
TOLERANCE = 1e-9

# The original streaming/staging field was float32.  All arithmetic now runs
# in float64, but a shard's RAW (un-averaged) per-product gradient sum must
# still fit in that field's finite range; otherwise the stored record could
# never have been represented there and the step must fail -- even if the
# full-batch float64 gradient happens to be finite.
RAW_FIELD_DTYPE = torch.float32
RAW_FIELD_FINITE_MAX = float(torch.finfo(RAW_FIELD_DTYPE).max)


class StepComputationError(RuntimeError):
    """A step cannot be computed, or a non-finite value appeared.

    The API layer catches this, restores the pre-step model state and reports
    a rolled-back step.
    """


@dataclass(frozen=True)
class SampleRecord:
    """One training sample: product id, query vector, 0/1 click label."""

    product_id: int
    query: Sequence[float]
    label: int


# ---------------------------------------------------------------------------
# Preset product vectors
# ---------------------------------------------------------------------------

def make_preset_products(
    n_products: int,
    dim: int,
    seed: int,
    scale: float = 0.5,
) -> torch.Tensor:
    """Deterministic float64 CPU product embedding matrix ``[n_products, dim]``."""
    if n_products < 1 or dim < 1:
        raise StepComputationError("n_products and dim must be positive")
    generator = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    products = torch.randn(int(n_products), int(dim), generator=generator, dtype=DTYPE)
    if scale != 1.0:
        products = products * float(scale)
    return products.contiguous()


def ensure_finite(tensor: torch.Tensor, what: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise StepComputationError(f"non-finite value encountered in {what}")


def clip_coefficient(norm: float, clip_threshold: float) -> float:
    """Global-norm clipping coefficient ``min(1, threshold / norm)``."""
    if not math.isfinite(clip_threshold) or clip_threshold <= 0.0:
        raise StepComputationError("clip_threshold must be a finite positive number")
    if not math.isfinite(norm):
        raise StepComputationError("pre-clip gradient norm is non-finite")
    if norm <= 0.0:
        return 1.0
    return min(1.0, float(clip_threshold) / float(norm))


def global_l2_norm(matrix: torch.Tensor) -> float:
    """Global L2 (Frobenius) norm over every element of the gradient matrix."""
    return float(torch.linalg.vector_norm(matrix, ord=2, dtype=DTYPE))


# ---------------------------------------------------------------------------
# Neumaier compensated summation
# ---------------------------------------------------------------------------

class CompensatedSum:
    """Element-wise Neumaier (Kahan-Babuska) compensated running sum.

    Plain float64 addition silently drops small terms next to large ones
    (``1e16 + 1.0 == 1e16``).  When the staging table holds only one row, an
    opposing ``+1e16`` / ``-1e16`` pair can be merged before the small
    residual contributions arrive; without compensation those residuals are
    lost, the step still "succeeds" and the product vector never updates.
    Keeping a per-element correction term makes the final sum independent of
    insertion order and of where the bounded stage flushes.
    """

    __slots__ = ("total", "compensation")

    def __init__(self, dim: int):
        self.total = torch.zeros(dim, dtype=DTYPE)
        self.compensation = torch.zeros(dim, dtype=DTYPE)

    def add(self, value: torch.Tensor) -> None:
        value = value.to(dtype=DTYPE)
        larger = torch.abs(self.total) >= torch.abs(value)
        # c += (t_big - (t_big + x)) + x_small  -- the part of x that was lost.
        lost = torch.where(
            larger,
            (self.total - (self.total + value)) + value,
            (value - (value + self.total)) + self.total,
        )
        self.compensation = self.compensation + lost
        self.total = self.total + value

    def absorb(self, other: "CompensatedSum") -> None:
        """Merge another compensated sum without losing either correction.

        Materialising ``other.value()`` first would re-round and drop the
        small correction term next to the large total (the same failure mode
        as naive addition), so the total and the compensation are folded in
        as two separate contributions and their corrections survive every
        bounded-stage flush.
        """
        self.add(other.total)
        self.add(other.compensation)

    def value(self) -> torch.Tensor:
        return self.total + self.compensation


# ---------------------------------------------------------------------------
# Counting reader + bounded staged merger
# ---------------------------------------------------------------------------

class CountingSampleReader:
    """Single-pass reader over shards/samples that counts every record read.

    Each sample record is yielded exactly once as ``(shard_index, sample)``;
    :attr:`reads` is incremented at the moment the record is read.
    """

    def __init__(self, shards: Sequence[Sequence[SampleRecord]]):
        self.shards = shards
        self.reads = 0

    def read_all(self) -> Iterator[tuple[int, SampleRecord]]:
        for shard_index, shard in enumerate(self.shards):
            for sample in shard:
                self.reads += 1
                yield shard_index, sample


class BoundedStagedMerger:
    """Merge per-product gradient contributions through a bounded row stage.

    ``stage`` holds at most ``max_rows`` rows (the "暂存梯度" table).  Rows are
    keyed by product id and contributions for the same product are summed while
    they co-reside.  When a contribution for a *new* product arrives and the
    stage is full, all staged rows are flushed into the unbounded ``merged``
    accumulator and the new row takes the freed slot.  The peak number of
    rows ever present in the stage is recorded in :attr:`peak_rows`.

    Every running sum (both staged rows and flushed accumulator rows) is a
    :class:`CompensatedSum`, so flushing a row mid-way through a product's
    contributions cannot drop small terms next to large ones regardless of
    the cap (including ``max_rows == 1``), the sharding or the sample order.
    """

    def __init__(self, max_rows: int, dim: int):
        if not isinstance(max_rows, int) or max_rows < 1:
            raise StepComputationError("max_staged_rows must be an integer >= 1")
        self.max_rows = int(max_rows)
        self.dim = int(dim)
        self.stage: dict[int, CompensatedSum] = {}
        self.merged: dict[int, CompensatedSum] = {}
        self.peak_rows = 0
        self.flush_count = 0

    def add(self, product_id: int, contribution: torch.Tensor) -> None:
        if product_id in self.stage:
            # Out-of-place compensated add: never mutate a tensor that may be shared.
            self.stage[product_id].add(contribution)
        elif len(self.stage) < self.max_rows:
            row = CompensatedSum(self.dim)
            row.add(contribution.detach())
            self.stage[product_id] = row
        else:
            self._flush()
            row = CompensatedSum(self.dim)
            row.add(contribution.detach())
            self.stage[product_id] = row
        if len(self.stage) > self.peak_rows:
            self.peak_rows = len(self.stage)

    def _flush(self) -> None:
        for product_id, staged_sum in self.stage.items():
            if product_id in self.merged:
                self.merged[product_id].absorb(staged_sum)
            else:
                carried = CompensatedSum(self.dim)
                carried.absorb(staged_sum)
                self.merged[product_id] = carried
        self.stage.clear()
        self.flush_count += 1

    def finalize(self) -> dict[int, torch.Tensor]:
        """Flush the residual stage and return the global per-product sums."""
        self._flush()
        return {pid: running.value().detach().clone() for pid, running in self.merged.items()}


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class PathResult:
    """Result of one training path (reference or sharded)."""

    grad_full: torch.Tensor          # [N, D] mean per-product gradient, pre-clip
    clipped_grad: torch.Tensor      # [N, D] after global norm clipping
    products_after: torch.Tensor    # [N, D] after one SGD step
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    clip_coef: float
    clip_applied: bool
    loss_before_update: float
    click_probs_before: list[float]
    click_probs_after: list[float]


@dataclass
class ShardedReport:
    result: PathResult
    num_shards: int
    num_samples: int
    sample_reads: int
    peak_staged_rows: int
    flush_count: int
    shard_sample_counts: list[int]
    product_ids_seen: list[int]
    shard_partials_raw: list[dict[int, torch.Tensor]] = field(default_factory=list)
    merged_gradients: dict[int, torch.Tensor] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Path 1: whole-batch reference
# ---------------------------------------------------------------------------

def reference_whole_batch(
    products0: torch.Tensor,
    samples: Sequence[SampleRecord],
    lr: float,
    clip_threshold: float,
) -> PathResult:
    """Compute the full-step update in one materialised float64 batch.

    All samples are materialised together; logits and the mean BCE loss are
    evaluated in one shot with PyTorch.  The gradient, however, is the closed
    form ``(sigmoid(z) - y) * q`` accumulated per product with the same
    :class:`CompensatedSum` as the streaming path: plain autograd reverse-mode
    accumulation (``index_add`` over the gathered rows) is summation-order
    sensitive in float64, so at magnitudes such as ``1e16`` it can return
    ``0.0``, ``1.0`` or ``2.0`` for the same batch depending on row order.
    Compensated accumulation makes this oracle independent of sample order and
    keeps it an exact, independently materialised counterpart of the sharded
    bounded-staging path (the two must match within ``1e-9``).
    """
    _validate_hparams(lr, clip_threshold, max_staged_rows=1)
    p0 = _as_float64(products0)
    ensure_finite(p0, "preset product vectors")
    n_products, dim = p0.shape
    if len(samples) == 0:
        raise StepComputationError("cannot run a step without samples")

    pids = torch.empty(len(samples), dtype=torch.long)
    queries = torch.empty((len(samples), dim), dtype=DTYPE)
    labels = torch.empty(len(samples), dtype=DTYPE)

    for i, sample in enumerate(samples):
        pid = _check_product_id(sample.product_id, n_products, position=i)
        q = _query_tensor(sample.query, dim, position=i)
        label = _check_label(sample.label, position=i)
        pids[i] = pid
        queries[i] = q
        labels[i] = float(label)

    # Same initial values, cloned so the caller's matrix is never touched.
    parameters = p0.detach().clone()
    logits = (parameters[pids] * queries).sum(dim=1)
    ensure_finite(logits, "reference logits")

    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="mean")
    if not bool(torch.isfinite(loss)):
        raise StepComputationError("reference loss is non-finite")

    # Closed-form per-sample BCE gradient contributions, then order-independent
    # per-product compensated sums (mean over the whole step, like the shard path).
    factors = torch.sigmoid(logits) - labels
    contributions = factors.unsqueeze(dim=1) * queries
    ensure_finite(contributions, "reference gradient contributions")

    running: dict[int, CompensatedSum] = {}
    for i in range(contributions.shape[0]):
        pid = int(pids[i])
        if pid not in running:
            running[pid] = CompensatedSum(dim)
        running[pid].add(contributions[i].detach())

    grad = torch.zeros((n_products, dim), dtype=DTYPE)
    total_samples = len(samples)
    for pid, row_sum in running.items():
        grad[pid] = row_sum.value() / float(total_samples)
    ensure_finite(grad, "reference gradient")

    norm_before = global_l2_norm(grad)
    coef = clip_coefficient(norm_before, clip_threshold)
    clipped = grad * coef
    norm_after = global_l2_norm(clipped)

    products_after = p0.clone() - float(lr) * clipped
    ensure_finite(products_after, "reference updated product vectors")

    with torch.no_grad():
        probs_before = torch.sigmoid(logits).tolist()
        logits_after = (products_after[pids] * queries).sum(dim=1)
        probs_after = torch.sigmoid(logits_after).tolist()

    return PathResult(
        grad_full=grad.detach(),
        clipped_grad=clipped.detach(),
        products_after=products_after,
        grad_norm_before_clip=norm_before,
        grad_norm_after_clip=norm_after,
        clip_coef=coef,
        clip_applied=coef < 1.0,
        loss_before_update=float(loss.detach()),
        click_probs_before=[float(x) for x in probs_before],
        click_probs_after=[float(x) for x in probs_after],
    )


# ---------------------------------------------------------------------------
# Path 2: sharded streaming with bounded gradient staging
# ---------------------------------------------------------------------------

def run_sharded_step(
    products0: torch.Tensor,
    shards: Sequence[Sequence[SampleRecord]],
    lr: float,
    clip_threshold: float,
    max_staged_rows: int,
) -> ShardedReport:
    """Stream shards, merge by product through the bounded stage, clip, SGD."""
    _validate_hparams(lr, clip_threshold, max_staged_rows)
    p0 = _as_float64(products0)
    ensure_finite(p0, "preset product vectors")
    n_products, dim = p0.shape

    if not shards:
        raise StepComputationError("request must contain at least one shard")

    merger = BoundedStagedMerger(max_rows=max_staged_rows, dim=dim)
    reader = CountingSampleReader(shards)

    logits_before: list[torch.Tensor] = []
    pids_all: list[int] = []
    queries_all: list[torch.Tensor] = []
    labels_all: list[float] = []
    shard_partials: list[dict[int, torch.Tensor]] = []
    shard_counts: list[int] = []
    seen_ids: list[int] = []
    seen_set: set[int] = set()

    current_shard = -1
    partial: dict[int, CompensatedSum] = {}
    shard_count = 0
    for shard_index, sample in reader.read_all():
        if shard_index != current_shard:
            if current_shard >= 0:
                closed = _close_shard_partial(partial, current_shard)
                shard_partials.append(closed)
                shard_counts.append(shard_count)
            current_shard = shard_index
            partial = {}
            shard_count = 0

        shard_count += 1
        read_no = reader.reads
        pid = _check_product_id(sample.product_id, n_products, position=read_no - 1)
        q = _query_tensor(sample.query, dim, position=read_no - 1)
        label = _check_label(sample.label, position=read_no - 1)

        logit = torch.dot(p0[pid], q)
        ensure_finite(logit, f"logit of sample read #{read_no}")
        probability = torch.sigmoid(logit)
        ensure_finite(probability, f"click probability of sample read #{read_no}")

        # d BCE / d logit = sigmoid(logit) - y
        factor = probability - torch.tensor(float(label), dtype=DTYPE)
        contribution = factor * q
        ensure_finite(contribution, f"gradient contribution of sample read #{read_no}")
        # A single raw contribution must already be representable by the
        # original float32 staging field; otherwise it would have overflowed
        # before any (possibly cancelling) later contribution could arrive.
        if bool(torch.any(torch.abs(contribution) > RAW_FIELD_FINITE_MAX)):
            offending = float(torch.max(torch.abs(contribution)))
            raise StepComputationError(
                f"gradient contribution of sample read #{read_no} exceeds the "
                f"{RAW_FIELD_DTYPE} field range (max |element|={offending:.6e}, "
                f"limit={RAW_FIELD_FINITE_MAX:.6e})"
            )

        merger.add(pid, contribution)

        if pid not in partial:
            partial[pid] = CompensatedSum(dim)
        partial[pid].add(contribution)

        if pid not in seen_set:
            seen_set.add(pid)
            seen_ids.append(pid)

        logits_before.append(logit.detach().clone())
        pids_all.append(pid)
        queries_all.append(q)
        labels_all.append(float(label))

    # Close the final shard (also validates its raw sums against the field range).
    shard_partials.append(_close_shard_partial(partial, current_shard))
    shard_counts.append(shard_count)

    total_samples = reader.reads
    if total_samples == 0:
        raise StepComputationError("all shards are empty; there is no sample to train on")

    merged_sums = merger.finalize()

    # Global mean over the whole step (all shards together), per product.
    grad_full = torch.zeros((n_products, dim), dtype=DTYPE)
    merged_gradients: dict[int, torch.Tensor] = {}
    for pid, row_sum in merged_sums.items():
        gradient = row_sum / float(total_samples)
        ensure_finite(gradient, f"merged gradient row for product {pid}")
        grad_full[pid] = gradient
        merged_gradients[pid] = gradient

    norm_before = global_l2_norm(grad_full)
    coef = clip_coefficient(norm_before, clip_threshold)
    clipped_grad = grad_full * coef
    norm_after = global_l2_norm(clipped_grad)

    products_after = p0.clone() - float(lr) * clipped_grad
    ensure_finite(products_after, "updated product vectors")

    # Reporting quantities (loss / probabilities) reuse the already-read values;
    # no sample is read a second time.
    z_all = torch.stack(logits_before)
    y_all = torch.tensor(labels_all, dtype=DTYPE)
    loss = float(
        F.binary_cross_entropy_with_logits(z_all, y_all, reduction="mean")
    )
    if not math.isfinite(loss):
        raise StepComputationError("sharded loss is non-finite")

    q_matrix = torch.stack(queries_all)
    pid_tensor = torch.tensor(pids_all, dtype=torch.long)
    with torch.no_grad():
        probs_before = torch.sigmoid(z_all).tolist()
        logits_after = (products_after[pid_tensor] * q_matrix).sum(dim=1)
        probs_after = torch.sigmoid(logits_after).tolist()

    result = PathResult(
        grad_full=grad_full,
        clipped_grad=clipped_grad,
        products_after=products_after,
        grad_norm_before_clip=norm_before,
        grad_norm_after_clip=norm_after,
        clip_coef=coef,
        clip_applied=coef < 1.0,
        loss_before_update=loss,
        click_probs_before=[float(x) for x in probs_before],
        click_probs_after=[float(x) for x in probs_after],
    )

    return ShardedReport(
        result=result,
        num_shards=len(shards),
        num_samples=total_samples,
        sample_reads=total_samples,
        peak_staged_rows=merger.peak_rows,
        flush_count=merger.flush_count,
        shard_sample_counts=shard_counts,
        product_ids_seen=sorted(seen_ids),
        shard_partials_raw=shard_partials,
        merged_gradients=merged_gradients,
    )


# ---------------------------------------------------------------------------
# Comparison helper (the "two paths from the same initial values" check)
# ---------------------------------------------------------------------------

@dataclass
class ComparisonReport:
    norm_abs_diff: float
    max_param_abs_diff: float
    loss_abs_diff: float
    norm_match: bool
    params_match: bool
    match: bool
    tolerance: float = TOLERANCE


def compare_paths(
    products0: torch.Tensor,
    flat_samples: Sequence[SampleRecord],
    shards: Sequence[Sequence[SampleRecord]],
    lr: float,
    clip_threshold: float,
    max_staged_rows: int,
    tolerance: float = TOLERANCE,
) -> tuple[PathResult, ShardedReport, ComparisonReport]:
    """Run reference and sharded paths from the SAME initial matrix.

    The initial matrix is cloned inside each path, so both genuinely start
    from identical values and neither path mutates the caller's matrix.
    """
    ref = reference_whole_batch(products0, flat_samples, lr, clip_threshold)
    sharded = run_sharded_step(
        products0, shards, lr, clip_threshold, max_staged_rows
    )

    norm_diff = abs(ref.grad_norm_before_clip - sharded.result.grad_norm_before_clip)
    param_diff = float(
        torch.max(torch.abs(ref.products_after - sharded.result.products_after))
    )
    loss_diff = abs(ref.loss_before_update - sharded.result.loss_before_update)

    norm_match = norm_diff <= tolerance
    params_match = param_diff <= tolerance
    return ref, sharded, ComparisonReport(
        norm_abs_diff=norm_diff,
        max_param_abs_diff=param_diff,
        loss_abs_diff=loss_diff,
        norm_match=norm_match,
        params_match=params_match,
        match=norm_match and params_match,
        tolerance=tolerance,
    )


# ---------------------------------------------------------------------------
# Small validation / conversion helpers
# ---------------------------------------------------------------------------

def _as_float64(matrix: torch.Tensor) -> torch.Tensor:
    if not isinstance(matrix, torch.Tensor):
        matrix = torch.as_tensor(matrix, dtype=DTYPE)
    if matrix.dtype != DTYPE:
        matrix = matrix.to(dtype=DTYPE)
    if matrix.ndim != 2:
        raise StepComputationError("product vectors must be a 2D matrix [n_products, dim]")
    return matrix


def _ensure_raw_sum_in_field_range(
    row: torch.Tensor, product_id: int, shard_index: int
) -> None:
    """Reject shard raw (un-averaged) sums the original field cannot hold.

    The original streaming/staging field is float32
    (:data:`RAW_FIELD_DTYPE`).  A shard's per-product raw gradient sum must
    stay inside its finite range even though the merge now accumulates in
    float64: if it does not, the record could never have been represented by
    that field and the step fails -- irrespective of whether the full-batch
    float64 gradient would cancel back to a finite value.
    """
    ensure_finite(row, f"shard {shard_index} raw gradient sum for product {product_id}")
    if bool(torch.any(torch.abs(row) > RAW_FIELD_FINITE_MAX)):
        offending = float(torch.max(torch.abs(row)))
        raise StepComputationError(
            f"shard {shard_index} raw gradient sum for product {product_id} "
            f"exceeds the {RAW_FIELD_DTYPE} field range "
            f"(max |element|={offending:.6e}, limit={RAW_FIELD_FINITE_MAX:.6e}); "
            "step rejected even though the full-batch gradient may be finite"
        )


def _close_shard_partial(
    partial: dict[int, "CompensatedSum"], shard_index: int
) -> dict[int, torch.Tensor]:
    """Materialise one shard's per-product raw sums and validate their range."""
    closed: dict[int, torch.Tensor] = {}
    for pid, running in partial.items():
        row = running.value().detach().clone()
        _ensure_raw_sum_in_field_range(row, product_id=pid, shard_index=shard_index)
        closed[pid] = row
    return closed


def _validate_hparams(lr: float, clip_threshold: float, max_staged_rows: int) -> None:
    if not math.isfinite(lr) or lr <= 0.0:
        raise StepComputationError("learning rate lr must be a finite positive number")
    if not math.isfinite(clip_threshold) or clip_threshold <= 0.0:
        raise StepComputationError("clip_threshold must be a finite positive number")
    if not isinstance(max_staged_rows, int) or max_staged_rows < 1:
        raise StepComputationError("max_staged_rows must be an integer >= 1")


def _check_product_id(product_id: int, n_products: int, position: int) -> int:
    pid = int(product_id)
    if pid < 0 or pid >= n_products:
        raise StepComputationError(
            f"product_id {pid} at sample position {position} is out of range "
            f"[0, {n_products})"
        )
    return pid


def _check_label(label: int, position: int) -> int:
    lab = int(label)
    if lab not in (0, 1):
        raise StepComputationError(
            f"label {lab} at sample position {position} must be 0 or 1"
        )
    return lab


def _query_tensor(query: Sequence[float], dim: int, position: int) -> torch.Tensor:
    try:
        q = torch.as_tensor(list(query), dtype=DTYPE)
    except (TypeError, ValueError, RuntimeError) as exc:  # pragma: no cover
        raise StepComputationError(
            f"query at sample position {position} is not numeric: {exc}"
        ) from exc
    if q.ndim != 1 or q.shape[0] != dim:
        raise StepComputationError(
            f"query dimension at sample position {position} is {tuple(q.shape)}, "
            f"expected ({dim},)"
        )
    ensure_finite(q, f"query at sample position {position}")
    return q
