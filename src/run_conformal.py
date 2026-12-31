"""RQ3: coverage of ordinary and class-wise conformal sets (Table 5)."""
import argparse

import numpy as np
import pandas as pd

from common import (EVENTS, NET_PENALTY, NODATA, OUT, Basin, calibrate, fit_trees, interval,
                    margin, sigmoid)

ALPHA = .1
MEASURES = ["class-wise: flooded covered", "class-wise: dry covered", "class-wise: uncertain",
            "ordinary: flooded covered", "ordinary: dry covered", "ordinary: uncertain",
            "mapped as flood only", "of those, flooded"]


def threshold(r):
    level = min(1, np.ceil((len(r) + 1) * (1 - ALPHA)) / len(r))
    return np.quantile(r, level, method="higher")


def summary(d):
    wet, dry = d[d.y == 1], d[d.y == 0]
    only = d.c1 & ~d.c0
    return [wet.c1.mean(), dry.c0.mean(), (d.c1 == d.c0).mean(), wet.o1.mean(), dry.o0.mean(),
            (d.o1 == d.o0).mean(), only.mean(), d[only].y.mean()]


def main(name):
    B = Basin(name)
    parts = []
    for k in range(5):
        for f in range(5):
            events, held = [j for j in range(5) if j != k], (f + 1) % 5
            mask = (B.fold != f) & (B.fold != held)
            i, y = B.rows(mask, events)
            off = calibrate(B.m, i, y)
            p = sigmoid(off + margin(fit_trees(B.F, i, y, off, NET_PENALTY, B.g), B.F))
            ic, yc = B.rows(B.fold == held, events)
            r = np.where(yc == 1, 1 - p[ic], p[ic])
            wet, dry, both = threshold(r[yc == 1]), threshold(r[yc == 0]), threshold(r)
            t = np.where((B.fold == f) & (B.Y[:, k] < NODATA))[0]
            q = p[t]
            parts.append(pd.DataFrame(dict(block=B.block[t], y=B.Y[t, k], c1=1 - q <= wet,
                                           c0=q <= dry, o1=1 - q <= both, o0=q <= both)))
    d = pd.concat(parts, ignore_index=True)
    rows = {b: np.where(d.block == b)[0] for b in B.blocks}
    rng = np.random.default_rng(2)
    boot = np.array([summary(d.iloc[np.concatenate([rows[b] for b in rng.choice(B.blocks, len(B.blocks))])])
                     for _ in range(200)])
    t = pd.DataFrame(dict(measure=MEASURES, value=np.round(summary(d), 3),
                          low95=[interval(c)[0] for c in boot.T],
                          high95=[interval(c)[1] for c in boot.T]))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / name / "coverage.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basin", required=True, choices=list(EVENTS))
    main(ap.parse_args().basin)
