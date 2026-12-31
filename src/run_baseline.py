"""RQ1: skill on random points against unseen places and years (Table 3)."""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import EVENTS, NODATA, OUT, Basin, interval

warnings.filterwarnings("ignore")


def models():
    yield "Logistic regression, 2 factors", [0, 5], make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=500))
    yield "Boosted trees, 8 factors", list(range(8)), HistGradientBoostingClassifier(
        max_iter=200, learning_rate=.08, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1, random_state=0)


def main(name):
    B = Basin(name)
    idx, y = B.rows(np.ones(B.n, bool), range(5))
    event = np.concatenate([np.full((B.Y[:, j] < NODATA).sum(), j) for j in range(5)])
    rng = np.random.default_rng(0)
    fold = dict(zip(rng.permutation(B.blocks), np.arange(len(B.blocks)) % 5))
    place = np.array([fold[b] for b in B.block])[idx]
    point = rng.integers(0, 5, len(y))
    splits = {
        "Random": [(point != f, point == f) for f in range(5)],
        "Unseen places": [(place != f, place == f) for f in range(5)],
        "Unseen year": [(event != k, event == k) for k in range(5)],
        "Unseen place and year": [((event != k) & (place != f), (event == k) & (place == f))
                                  for k in range(5) for f in range(5)],
    }
    scores = {}
    for test, parts in splits.items():
        for label, cols, model in models():
            p = np.zeros(len(y))
            for tr, te in parts:
                model.fit(B.X[idx[tr]][:, cols], y[tr])
                p[te] = model.predict_proba(B.X[idx[te]][:, cols])[:, 1]
            scores[test, label] = p
    past = np.zeros(len(y))
    for j in range(5):
        other = [k for k in range(5) if k != j]
        seen = np.where(B.Y[:, other] < NODATA, B.Y[:, other], np.nan).astype(float)
        past[event == j] = np.nan_to_num(np.nanmean(seen, 1), nan=.1)[idx[event == j]]
    scores["Unseen year", "Past flood frequency"] = past

    b = np.searchsorted(B.blocks, B.block[idx])
    n = len(B.blocks)
    draws = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float)[b] for _ in range(200)]
    rows = []
    for (test, label), p in scores.items():
        lo, hi = interval([average_precision_score(y, p, sample_weight=w) for w in draws])
        rows.append((test, label, round(average_precision_score(y, p), 3),
                     round(roc_auc_score(y, p), 3), lo, hi))
    t = pd.DataFrame(rows, columns=["test", "model", "PR_AUC", "ROC_AUC", "low95", "high95"])
    (OUT / name).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / name / "baseline.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basin", required=True, choices=list(EVENTS))
    main(ap.parse_args().basin)
