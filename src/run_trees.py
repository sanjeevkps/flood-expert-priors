"""RQ2 with boosted trees: gain from expert weights at different label supplies.

About ten minutes per basin on two processor cores. Finished repeats are kept,
so a stopped run can be started again.
"""
import argparse

import numpy as np

from common import (EVENTS, OUT, TREE_SIZES, Basin, calibrate, choose_penalty, fit_trees,
                    margin, pr_auc, repeats)

MODELS = ["none", "expert as input", "expert prior", "shuffled prior", "expert map only"]


def with_prior(B, score, mask, events, test):
    penalty = choose_penalty(B, score, mask, events)
    i, y = B.rows(mask, events)
    off = calibrate(score, i, y)
    model = fit_trees(B.F, i, y, off, penalty, B.g)
    return off[test] + margin(model, B.F[test]), off[test]


def main(name, sizes, max_repeats):
    B = Basin(name)
    folder = OUT / name / "trees"
    folder.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        table = []
        for d in range(min(repeats(n), max_repeats)):
            path = folder / f"{n}_{d}.npz"
            if not path.exists():
                P = np.zeros((5, B.n), np.float32)
                T = np.zeros(B.n, np.uint8)
                for f in range(5):
                    mask, events, test, k, rng = B.split(n, d, f)
                    T[test] = B.Y[test, k]
                    i, y = B.rows(mask, events)
                    c = B.constant_offset(y)
                    P[0, test] = c[test] + margin(fit_trees(B.F, i, y, c), B.F[test])
                    P[1, test] = c[test] + margin(fit_trees(B.F_expert, i, y, c), B.F_expert[test])
                    P[2, test], P[4, test] = with_prior(B, B.m, mask, events, test)
                    P[3, test], _ = with_prior(B, B.shuffled_map(rng), mask, events, test)
                np.savez_compressed(path, scores=P, labels=T)
            r = np.load(path)
            table.append([pr_auc(r["labels"], s) for s in r["scores"]])
        print(name, "blocks", n, dict(zip(MODELS, np.mean(table, 0).round(3).tolist())), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basin", required=True, choices=list(EVENTS))
    ap.add_argument("--sizes", type=int, nargs="+", default=TREE_SIZES)
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    main(a.basin, a.sizes, a.repeats)
