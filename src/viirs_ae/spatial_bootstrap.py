
"""Paired spatial-block bootstrap for matched reconstruction targets."""

import numpy as np


def paired_spatial_bootstrap(
    prediction_a,
    prediction_b,
    target,
    original_mask,
    score_mask,
    block_ids,
    source_blocks,
    *,
    seed=2026,
    replicates=1000,
    confidence=0.95
):
    a = np.asarray(prediction_a, dtype=np.float64)
    b = np.asarray(prediction_b, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)

    original = np.asarray(original_mask)
    score = np.asarray(score_mask)
    blocks = np.asarray(block_ids)

    if y.ndim != 2:
        raise ValueError("Target must be two-dimensional")

    if not (
        a.shape == b.shape == y.shape
        == original.shape == score.shape
    ):
        raise ValueError("Shape mismatch")

    if blocks.ndim != 1 or len(blocks) != len(y):
        raise ValueError("Block alignment mismatch")

    if not np.isin(original, [0, 1]).all():
        raise ValueError("Nonbinary original mask")

    if not np.isin(score, [0, 1]).all():
        raise ValueError("Nonbinary score mask")

    original = original.astype(bool)
    score = score.astype(bool)

    if (score & ~original).any():
        raise ValueError("Naturally missing target scored")

    if not all(
        np.isfinite(v[score]).all()
        for v in (a, b, y)
    ):
        raise ValueError("Nonfinite scored values")

    if not isinstance(replicates, (int, np.integer)):
        raise ValueError("Replicates must be integer")

    if replicates < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")

    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Invalid random seed")

    if any(
        not isinstance(v, (str, np.str_)) or not v.strip()
        for v in blocks
    ):
        raise ValueError("Block IDs must be nonempty strings")

    sources = list(source_blocks)

    if not sources:
        raise ValueError("No physical sources")

    partition = []

    for source in sources:
        indices = list(source_blocks[source])

        if not indices:
            raise ValueError("Empty source definition")

        if any(
            not isinstance(i, (int, np.integer))
            for i in indices
        ):
            raise ValueError("Invalid feature index")

        partition.extend(indices)

    if sorted(partition) != list(range(y.shape[1])):
        raise ValueError("Invalid source partition")

    unique_blocks, inverse = np.unique(
        blocks, return_inverse=True
    )

    n_blocks = len(unique_blocks)
    n_sources = len(sources)

    counts = np.zeros(
        (n_blocks, n_sources), dtype=np.int64
    )

    sse_a = np.zeros(
        (n_blocks, n_sources), dtype=np.float64
    )

    sse_b = np.zeros_like(sse_a)

    for j, source in enumerate(sources):

        idx = list(source_blocks[source])

        local = score[:, idx]

        row, col = np.nonzero(local)

        if len(row) == 0:
            continue

        feature = np.asarray(idx)[col]

        error_a = (
            a[row, feature] - y[row, feature]
        ) ** 2

        error_b = (
            b[row, feature] - y[row, feature]
        ) ** 2

        if not (
            np.isfinite(error_a).all()
            and np.isfinite(error_b).all()
        ):
            raise ValueError("Squared error overflow")

        counts[:, j] = np.bincount(
            inverse[row],
            minlength=n_blocks
        )

        sse_a[:, j] = np.bincount(
            inverse[row],
            weights=error_a,
            minlength=n_blocks
        )

        sse_b[:, j] = np.bincount(
            inverse[row],
            weights=error_b,
            minlength=n_blocks
        )

    total_counts = counts.sum(axis=0)
    active = total_counts > 0

    result = {
        "seed": int(seed),
        "replicates_requested": int(replicates),
        "confidence_level": float(confidence),
        "spatial_blocks": int(n_blocks),
        "target_count": int(score.sum()),
        "active_sources": [
            s for s, keep in zip(sources, active)
            if keep
        ],
        "difference_definition": "model_b_minus_model_a",
        "replicates_valid": 0,
        "replicates_invalid": 0,
        "point_model_a": None,
        "point_model_b": None,
        "point_difference": None,
        "ci_lower": None,
        "ci_upper": None,
        "status": "not_evaluable"
    }

    if not active.any():
        return result, np.array([])

    point_a = np.mean(
        sse_a.sum(axis=0)[active]
        / total_counts[active]
    )

    point_b = np.mean(
        sse_b.sum(axis=0)[active]
        / total_counts[active]
    )

    result.update({
        "point_model_a": float(point_a),
        "point_model_b": float(point_b),
        "point_difference": float(point_b - point_a)
    })

    informative_blocks = int(
        (counts.sum(axis=1) > 0).sum()
    )

    result["informative_blocks"] = informative_blocks

    if informative_blocks < 2:
        result["status"] = "insufficient_spatial_blocks"
        return result, np.array([])

    rng = np.random.default_rng(seed)

    draws = rng.integers(
        0, n_blocks,
        size=(replicates, n_blocks)
    )

    weights = np.zeros(
        (replicates, n_blocks), dtype=np.int64
    )

    for r, draw in enumerate(draws):
        weights[r] = np.bincount(
            draw, minlength=n_blocks
        )

    denominator = weights @ counts[:, active]

    # Preserve the original active source set.
    # Do not silently change the estimand.
    valid = (denominator > 0).all(axis=1)

    numerator_a = weights @ sse_a[:, active]
    numerator_b = weights @ sse_b[:, active]

    boot_a = (
        numerator_a[valid] / denominator[valid]
    ).mean(axis=1)

    boot_b = (
        numerator_b[valid] / denominator[valid]
    ).mean(axis=1)

    delta = boot_b - boot_a

    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite bootstrap difference")

    result["replicates_valid"] = int(valid.sum())
    result["replicates_invalid"] = int((~valid).sum())

    if not valid.all():
        result["status"] = "incomplete_source_support"
        return result, delta

    alpha = 1 - confidence

    lower, upper = np.quantile(
        delta,
        [alpha / 2, 1 - alpha / 2],
        method="linear"
    )

    result.update({
        "status": "evaluable",
        "ci_lower": float(lower),
        "ci_upper": float(upper)
    })

    return result, delta
