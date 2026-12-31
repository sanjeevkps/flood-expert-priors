"""Shared settings, data loading and models.

Two basins are used: 'ghaghara_rapti' (first basin) and 'kosi' (second basin,
tested with rules fixed before its data were seen).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

EVENTS = {
    "ghaghara_rapti": ["20170825", "20200926", "20210828", "20221010", "20240929"],
    "kosi": ["20170820", "20191003", "20200807", "20210823", "20240810"],
}
TREE_SIZES = (1, 2, 4, 8, 16, 99)          # 99 = all available blocks
NET_SIZES = ((4, 5), (1, 5), (99, 3))      # (training blocks, repeats)
PENALTIES = (0.0, 0.02, 0.1, 0.5, 2.0)
NET_PENALTY = 0.1
NODATA = 255

XGB_PARAMS = dict(
    max_depth=4, eta=0.1, min_child_weight=3, reg_lambda=1, subsample=0.8,
    colsample_bytree=0.8, tree_method="hist", nthread=2, base_score=0.0,
    seed=0, disable_default_eval_metric=1,
)

# Land cover code (ESA WorldCover) -> flood-proneness between 0 and 1
LAND_COVER_UTILITY = {10: 0, 20: .25, 30: .25, 40: .5, 60: .5, 50: .75, 80: 1, 90: 1}


def logit(p):
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def pr_auc(y, score):
    """PR-AUC over samples whose label is known."""
    known = y < NODATA
    return average_precision_score(y[known], score[known])


def repeats(n):
    """Number of block choices used for the trees."""
    return 5 if n == 99 else 10


class Basin:
    """Sampled locations of one basin, with labels, factors and expert map."""

    def __init__(self, name):
        self.name = name
        d = np.load(DATA / "processed" / f"{name}_samples.npz")
        self.X, self.Y, self.U, self.W = d["X"], d["Y"], d["U"], d["W"]
        self.row, self.col = d["rr"], d["cc"]
        self.n = len(self.X)
        scores = self.U @ self.W.T
        self.m = scores.mean(1)                    # expert map: mean of 11 sets
        self.v = scores.std(1, ddof=1)             # disagreement (standard deviation)
        self.g = np.exp(-self.v / np.median(self.v))
        self.block = (self.row * 30 // 20000) * 100 + self.col * 30 // 20000
        self.small_block = (self.row * 30 // 5000) * 1000 + self.col * 30 // 5000
        self.blocks = np.unique(self.block)
        order = np.random.default_rng(0).permutation(self.blocks)
        self.fold_of = dict(zip(order, np.arange(len(order)) % 5))
        self.fold = np.array([self.fold_of[b] for b in self.block])
        # factors for the models: eight terrain/river factors + land cover utility
        self.F = np.column_stack([self.X, self.U[:, 5]]).astype(np.float32)
        self.F_expert = np.column_stack([self.F, self.m, np.sqrt(self.v)]).astype(np.float32)

    def rows(self, mask, events):
        idx, y = [], []
        for j in events:
            q = np.where(mask & (self.Y[:, j] < NODATA))[0]
            idx.append(q)
            y.append(self.Y[q, j])
        return np.concatenate(idx), np.concatenate(y).astype(float)

    def split(self, n, draw, fold):
        """Training blocks, training events, test rows and the withheld event."""
        test_event = (fold + draw) % 5
        rng = np.random.default_rng([n, draw, fold])
        allowed = [b for b in self.blocks if self.fold_of[b] != fold]
        picked = rng.choice(allowed, min(n, len(allowed)), replace=False)
        mask = np.isin(self.block, picked)
        events = [j for j in range(5) if j != test_event]
        return mask, events, np.where(self.fold == fold)[0], test_event, rng

    def shuffled_map(self, rng):
        """Expert map with every weight set randomly reassigned to the factors."""
        return self.U @ np.array([rng.permutation(w) for w in self.W]).mean(0)

    def constant_offset(self, y):
        return np.full(self.n, logit(np.clip(y.mean(), .01, .9)))


def calibrate(score, idx, y, apply_to=None):
    """Turn an expert score into log-odds, with a slope that cannot be negative."""
    mu, sd = score.mean(), score.std()
    target = score if apply_to is None else apply_to
    z = (target - mu) / sd
    if y.sum() < 5 or y.sum() > len(y) - 5:
        return logit(.11) + 1.5 * z
    fit = LogisticRegression(C=1.).fit(((score - mu) / sd)[idx, None], y)
    return fit.intercept_[0] + max(fit.coef_[0, 0], 0) * z


def fit_trees(F, idx, y, offset, penalty=0.0, g=None):
    """Boosted trees that learn a deviation from `offset`.

    The deviation f is penalised by penalty * g(x) * f**2.
    """
    data = xgb.DMatrix(F[idx], label=y)
    base = offset[idx]
    w = 0 if penalty == 0 else 2 * penalty * g[idx]

    def objective(f, _):
        p = sigmoid(base + f)
        return p - y + w * f, np.maximum(p * (1 - p), 1e-6) + w

    return xgb.train(XGB_PARAMS, data, 100, obj=objective)


def margin(model, F):
    return model.predict(xgb.DMatrix(F), output_margin=True)


def choose_penalty(basin, score, mask, events):
    """Pick the penalty on an inner split of the training blocks."""
    groups = basin.block if len(np.unique(basin.block[mask])) > 1 else basin.small_block
    ids = np.unique(groups[mask])
    half = np.isin(groups, ids[::2])
    i1, y1 = basin.rows(mask & half, events)
    i2, y2 = basin.rows(mask & ~half, events)
    if min(y1.sum(), y2.sum()) < 5:
        return PENALTIES[-1]
    off = calibrate(score, i1, y1)
    skill = [average_precision_score(
        y2, off[i2] + margin(fit_trees(basin.F, i1, y1, off, p, basin.g), basin.F[i2]))
        for p in PENALTIES]
    return PENALTIES[int(np.argmax(skill))]


def bootstrap_means(sets, block_index, n_blocks, n_boot=1000, seed=3):
    """PR-AUC resampled over test blocks and over repeats.

    `sets` is a list with one (labels, [scores, ...]) pair per repeat.
    Returns point values (repeats x models) and bootstrap means (n_boot x models).
    """
    rng = np.random.default_rng(seed)
    weights = [np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks).astype(float)
               for _ in range(n_boot)]
    ranked, point = [], []
    for labels, scores in sets:
        q = labels < NODATA
        y, b = labels[q].astype(float), block_index[q]
        point.append([average_precision_score(y, s[q]) for s in scores])
        orders = [np.argsort(-s[q], kind="stable") for s in scores]
        ranked.append([(y[o], b[o]) for o in orders])
    boot = np.zeros((n_boot, len(sets[0][1])))
    for i, w in enumerate(weights):
        values = []
        for d in rng.integers(0, len(ranked), len(ranked)):
            row = []
            for y, b in ranked[d]:
                ww = w[b]
                tp, total = np.cumsum(y * ww), np.cumsum(ww)
                row.append((y * ww * tp / np.maximum(total, 1e-9)).sum() / tp[-1])
            values.append(row)
        boot[i] = np.mean(values, 0)
    return np.array(point), boot


def interval(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)
