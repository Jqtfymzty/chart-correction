"""Recompute the primary effect from 100 paired blocks without a GPU or model."""
from pathlib import Path

import numpy as np

from analyze_chart import DOMAINS, FAMILIES


def summarize(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if data.shape != (100,) or set(data["domain"]) != set(DOMAINS):
        raise ValueError("Expected 100 blocks split between ID and OOD")
    counts = {}
    for family, names in FAMILIES.items():
        values = np.stack([data[n] for n in names], axis=1)
        if (values < 0).any() or (values > 8).any():
            raise ValueError("A block contains eight questions")
        counts[family] = values.sum(axis=1)
        print(f"{family:10} {values.mean()/8:7.2%}   ({values.sum()}/{values.size*8})")

    # Each of the three seeds answers eight questions per mirror block.
    net = counts["xy"] - counts["sft"]
    if not np.array_equal(net, data["gained"] - data["lost"]):
        raise ValueError("Inconsistent paired outcomes")
    if not all((data[k] >= 0).all() and (data[k] <= 12).all()
               for k in ("sft_relevant", "xy_relevant")):
        raise ValueError("Four relevant edits per seed and block")

    rng = np.random.default_rng(241213)
    draws = np.zeros(10000)
    for domain in DOMAINS:
        ids = data["domain"] == domain
        if sorted(data["block"][ids]) != list(range(1, 51)):
            raise ValueError("A stratum must include blocks 1-50 exactly once")
        values = net[ids][np.argsort(data["block"][ids])]
        draws += rng.multinomial(50, np.full(50, 1/50), size=len(draws)) @ values
    lo, hi = np.quantile(draws / 24, [0.025, 0.975])  # counts per 2,400 trials -> percentage points
    print(f"xy - sft   {net.sum()/24:+.3f} pp   95% bootstrap CI [{lo:.3f}, {hi:.3f}]")
    print(f"Gained {data['gained'].sum()}, lost {data['lost'].sum()}, "
          f"blocks with a nonzero net change {np.count_nonzero(net)}/100")
    for family in ("sft", "xy"):
        print(f"Relevant edits, {family}: {data[family+'_relevant'].sum()}/1200")


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parent / "results" / "block_counts.csv")
