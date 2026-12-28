"""Convert paired top-k rankings to anonymous frequency tables."""

import csv

import numpy as np


def overlap(rankings, k):
    """Count common names per trial and player, ignoring list order."""
    left, right = rankings[:, 0, :, :k], rankings[:, 1, :, :k]
    return (left[..., None] == right[..., None, :]).sum(axis=(-2, -1))


def rows(data):
    # Axes: trial, sample size, half, pool, player, rank.
    expected = np.repeat(data["adjacent"][:, -1], 5, axis=0)
    if not np.array_equal(data["period"][:, -1], expected):
        raise ValueError("Reordering a full history changed the rankings")

    for pool, name in enumerate(["rebuilt", "fixed"]):
        for index, games in enumerate(data["caps"]):
            for k in (3, 5, 10):
                original = overlap(data["adjacent"][:, index, :, pool], k)[0]
                shuffled = overlap(data["shuffle"][:, index, :, pool], k).sum(axis=0)
                observations = np.column_stack((original, shuffled))
                pairs, counts = np.unique(observations, axis=0, return_counts=True)
                for pair, count in zip(pairs, counts):
                    yield name, games, k, *pair, count


if __name__ == "__main__":
    with np.load("rankings.npz") as data, open("histograms.csv", "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["pool", "games", "k", "chronological", "shuffled_total_5", "count"])
        writer.writerows(rows(data))
