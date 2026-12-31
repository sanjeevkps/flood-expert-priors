"""Gains from expert weights with 95% intervals (Tables 5 and 8, Figure 5)."""
import argparse

import numpy as np
import pandas as pd

from common import EVENTS, NET_SIZES, OUT, TREE_SIZES, Basin, bootstrap_means, interval, repeats


def summarise(learner, n, sets, B, n_boot):
    names = ["none", "prior", "shuffled"][:len(sets[0][1])]
    point, boot = bootstrap_means(sets, np.searchsorted(B.blocks, B.block), len(B.blocks), n_boot)
    row = dict(learner=learner, blocks="all" if n == 99 else n, repeats=len(sets))
    row.update({m: round(point[:, j].mean(), 3) for j, m in enumerate(names)})
    for a, b in (("prior", "none"), ("shuffled", "none"), ("prior", "shuffled")):
        if a in names and b in names:
            i, j = names.index(a), names.index(b)
            lo, hi = interval(boot[:, i] - boot[:, j])
            row.update({f"{a}-{b}": round((point[:, i] - point[:, j]).mean(), 3),
                        f"{a}-{b} low95": lo, f"{a}-{b} high95": hi})
    return row


def main(name, n_boot):
    B, rows = Basin(name), []
    trees = lambda n, d: np.load(OUT / name / "trees" / f"{n}_{d}.npz")
    for n, count in sorted(NET_SIZES):
        sets = [(trees(n, d)["labels"], list(np.load(OUT / name / "network" / f"{n}_{d}.npz")["scores"]))
                for d in range(count)]
        rows.append(summarise("network", n, sets, B, n_boot))
    for n in TREE_SIZES:
        sets = [(trees(n, d)["labels"], list(trees(n, d)["scores"][[0, 2, 3]]))
                for d in range(repeats(n))]
        rows.append(summarise("trees", n, sets, B, n_boot))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / name / "expert_value.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basin", required=True, choices=list(EVENTS))
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()
    main(a.basin, a.resamples)
