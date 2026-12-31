"""RQ2 with the convolutional network. Run run_trees.py first.

About 45 minutes per basin on two processor cores. Finished repeats are kept.
"""
import argparse

import numpy as np
import torch

from common import EVENTS, NET_PENALTY, NET_SIZES, OUT, Basin, calibrate, pr_auc
from network import load_patches, predict, train


def main(name, plan):
    torch.set_num_threads(2)
    B = Basin(name)
    patches, _ = load_patches(B)
    folder = OUT / name / "network"
    folder.mkdir(parents=True, exist_ok=True)
    for n, count in plan:
        for d in range(count):
            path = folder / f"{n}_{d}.npz"
            if not path.exists():
                # rows: none, expert prior, shuffled prior (not run with all blocks)
                P = np.zeros((2 if n == 99 else 3, B.n), np.float32)
                for f in range(5):
                    mask, events, test, _, rng = B.split(n, d, f)
                    i, y = B.rows(mask, events)
                    offsets = [(B.constant_offset(y), 0.), (calibrate(B.m, i, y), NET_PENALTY)]
                    if n != 99:
                        offsets.append((calibrate(B.shuffled_map(rng), i, y), NET_PENALTY))
                    for r, (off, penalty) in enumerate(offsets):
                        net = train(B, patches, mask, events, off, penalty, d)
                        P[r, test] = predict(net, patches, test, off)
                np.savez_compressed(path, scores=P)
            T = np.load(OUT / name / "trees" / f"{n}_{d}.npz")["labels"]
            print(name, "blocks", n, "repeat", d,
                  [round(pr_auc(T, s), 3) for s in np.load(path)["scores"]], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basin", required=True, choices=list(EVENTS))
    ap.add_argument("--quick", action="store_true", help="one repeat with one block, as a test")
    a = ap.parse_args()
    main(a.basin, ((1, 1),) if a.quick else NET_SIZES)
