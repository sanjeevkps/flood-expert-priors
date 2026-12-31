"""Train on all Ghaghara-Rapti labels, test on Kosi without retraining.

Run run_trees.py and run_network.py for Kosi first (about four minutes more).
"""
import numpy as np
import pandas as pd
import torch

from common import (NET_PENALTY, OUT, Basin, bootstrap_means, calibrate, choose_penalty,
                    fit_trees, interval, margin)
from network import load_patches, predict, train


def main():
    torch.set_num_threads(2)
    A, K = Basin("ghaghara_rapti"), Basin("kosi")
    everywhere, events, rows = np.ones(A.n, bool), list(range(5)), np.arange(K.n)
    i, y = A.rows(everywhere, events)
    rate = np.log(y.mean() / (1 - y.mean()))
    none_a, none_k = np.full(A.n, rate), np.full(K.n, rate)
    prior_a, prior_k = calibrate(A.m, i, y), calibrate(A.m, i, y, apply_to=K.m)
    penalty = choose_penalty(A, A.m, everywhere, events)
    trees_none = none_k + margin(fit_trees(A.F, i, y, none_a), K.F)
    trees_prior = prior_k + margin(fit_trees(A.F, i, y, prior_a, penalty, A.g), K.F)

    patches_a, scaling = load_patches(A)
    patches_k, _ = load_patches(K, scaling)       # Ghaghara-Rapti input scaling
    own_k, _ = load_patches(K)                    # Kosi input scaling, as a check
    sets = []
    for d in range(3):
        scores = []
        nets = [train(A, patches_a, everywhere, events, none_a, 0., d),
                train(A, patches_a, everywhere, events, prior_a, NET_PENALTY, d)]
        for p in (patches_k, own_k):
            scores += [predict(nets[0], p, rows, none_k), predict(nets[1], p, rows, prior_k)]
        trees = np.load(OUT / "kosi" / "trees" / f"99_{d}.npz")
        local = np.load(OUT / "kosi" / "network" / f"99_{d}.npz")["scores"]
        sets.append((trees["labels"], scores + [trees_none, trees_prior, local[0],
                                                trees["scores"][0], K.m]))
    names = ["network", "network + prior", "network, Kosi scaling", "network + prior, Kosi scaling",
             "trees", "trees + prior", "local network, all blocks", "local trees, all blocks",
             "expert map"]
    point, boot = bootstrap_means(sets, np.searchsorted(K.blocks, K.block), len(K.blocks), seed=7)
    t = pd.DataFrame([(m, round(point[:, j].mean(), 3), *interval(boot[:, j]))
                      for j, m in enumerate(names)], columns=["model", "PR_AUC", "low95", "high95"])
    t.to_csv(OUT / "kosi" / "cross_basin.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
