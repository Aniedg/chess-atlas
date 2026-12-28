"""Estimate the change in neighbour overlap when game histories are shuffled."""

import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PLAYERS = 80
SHUFFLES = 5
SETTINGS = set(product(("fixed", "rebuilt"), (50, 100, 250, 500, 1000), (3, 5, 10)))


def read_counts(path):
    """Recover paired observations within each setting. Rows cannot link players across settings."""
    groups = defaultdict(list)
    with open(path, newline="") as source:
        for row in csv.DictReader(source):
            key = row["pool"], int(row["games"]), int(row["k"])
            original = int(row["chronological"])
            total = int(row["shuffled_total_5"])
            count = int(row["count"])
            k = key[2]
            if key not in SETTINGS or not (0 <= original <= k and 0 <= total <= SHUFFLES * k):
                raise ValueError(f"Invalid setting or overlap in {row}")
            if count < 1 or len(groups[key]) + count > PLAYERS:
                raise ValueError(f"Invalid player count for {key}")
            groups[key].extend([(original, total / SHUFFLES)] * count)

    if groups.keys() != SETTINGS or any(len(group) != PLAYERS for group in groups.values()):
        raise ValueError("Expected 80 observations in each of 30 settings")
    return groups


def estimate(pairs):
    """Resample player differences, preserving the pairing between split methods."""
    chronological, shuffled = np.asarray(pairs).T
    difference = shuffled - chronological
    rng = np.random.default_rng(2026)
    samples = rng.choice(difference, size=(10_000, len(difference)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return {
        "chronological": float(chronological.mean()),
        "shuffled": float(shuffled.mean()),
        "gap": float(difference.mean()),
        "low": float(low),
        "high": float(high),
        "higher": int((difference > 0).sum()),
        "equal": int((difference == 0).sum()),
    }


def summarize(path=ROOT / "histograms.csv"):
    return [
        {"pool": pool, "games": games, "k": k, **estimate(pairs)}
        for (pool, games, k), pairs in sorted(read_counts(path).items())
    ]


if __name__ == "__main__":
    results = summarize()
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        if result["games"] == 1000 and result["k"] == 10:
            print(json.dumps(result, indent=2))
