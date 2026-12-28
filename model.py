"""Chess Atlas retrieval from per-player counts, separated from game ingestion."""

import numpy as np


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def standardize(values, reference_size, power=1):
    # In fixed mode, query players must never change the reference scale.
    reference = values[:reference_size]
    scale = reference.std(axis=0).clip(0.005) ** power
    return unit(((values - reference.mean(axis=0)) / scale).clip(-5, 5))


def phase_profile(counts, reference_size, own_only):
    """Combine board occupancy and residual move frequencies for a single phase."""
    pooled = counts.sum(axis=1)

    def positions(block):
        frequencies = block[:, 1:769] / block[:, :1].clip(1)
        if own_only:
            frequencies = frequencies.reshape(-1, 64, 12)[:, :, :6].reshape(len(block), -1)
        return standardize(frequencies, reference_size, 0.38 if own_only else 1)

    decisions = standardize(pooled[:, 769:] / pooled[:, :1].clip(1), reference_size)
    if not own_only:
        return unit(np.column_stack([positions(pooled), 0.5 * decisions]))

    # Shrink sparse colour-specific estimates toward the player's pooled profile.
    adjusted = counts + 40 * pooled[:, None, :] / pooled[:, None, :1].clip(1)
    return unit(np.column_stack([
        positions(pooled), 0.7 * positions(adjusted[:, 0]),
        0.7 * positions(adjusted[:, 1]), 0.35 * decisions,
    ]))


def encode(counts, adjustment, reference_size):
    """Input axes are player, colour, phase, and 785 replay statistics."""
    early, middle, end = counts.transpose(2, 0, 1, 3)
    phases = early, middle, end, early + middle + end

    def combine(weights, own_only):
        blocks = [phase_profile(p, reference_size, own_only) * w for p, w in zip(phases, weights)]
        return unit(np.column_stack(blocks))

    board = unit(np.column_stack([
        combine((1, 0.75, 0.35, 1), False),
        combine((1, 0.52, 0.22, 0.65), True),
    ]))
    totals = counts.sum(axis=(1, 2))
    rates = totals[:, 769:] / totals[:, :1].clip(1)
    reference = rates[:reference_size]
    z = (rates - reference.mean(axis=0)) / reference.std(axis=0).clip(0.005)
    return unit(np.column_stack([board, np.sqrt(0.26) * unit(z @ adjustment)]))


def rank(games, colours, k=10, archive=None):
    """Rank peers or a disjoint archive. Each game has three 785-column blocks."""
    n = len(games)
    counts = np.stack([
        np.einsum("ij,ijkl->ikl", (colours == side).astype(float), games)
        for side in (0, 1)
    ], axis=1)
    if archive is None:
        if not 1 <= k < n:
            raise ValueError("Need at least k other players")
        totals = counts.sum(axis=(1, 2))
        if np.any(totals[:, 0] <= 0):
            raise ValueError("Every player needs at least one decision")
        rates = totals[:, 769:] / totals[:, :1]
        scale = rates.std(axis=0).clip(0.005)
        z = (rates - rates.mean(axis=0)) / scale
        # Estimate the within-player contribution to the observed covariance.
        rows = games.sum(axis=2, dtype=float)
        residual = rows[:, :, 769:] - rows[:, :, :1] * rates[:, None, :]
        errors = (residual / scale / totals[:, None, :1]).reshape(-1, 16)
        covariance = z.T @ z / n
        signal = covariance - errors.T @ errors / n
        adjustment = np.linalg.pinv(covariance + 0.05 * np.eye(16)) @ signal
        vectors = encode(counts, adjustment, n)
        similarity = vectors @ vectors.T
        np.fill_diagonal(similarity, -np.inf)
    else:
        references, adjustment = archive
        size = len(references)
        if not 1 <= k <= size:
            raise ValueError("Insufficient reference players")
        vectors = encode(np.concatenate([references, counts]), adjustment, size)
        similarity = vectors[size:] @ vectors[:size].T
    return (-similarity).argsort(axis=1)[:, :k]
