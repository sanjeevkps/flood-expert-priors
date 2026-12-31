"""Draw the flood maps and result figures from data/ and outputs/.

The probability and uncertainty maps of Figure 6 are not redrawn here, because
they need the full terrain rasters. The finished figure is in figures/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from common import DATA, EVENTS, OUT
from prepare import clean_labels, read

BLUE, ORANGE, GREY = "#1F4E9E", "#C8641B", "#4D4D4D"
SHADES = ["#FFFFFF", "#A9CDE8", "#6CAAD6", "#3A82BE", "#1C5A9C", "#082F63"]
NAMES = {"ghaghara_rapti": "Ghaghara–Rapti", "kosi": "Kosi"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "legend.frameon": False})


def flood_map(ax, basin):
    folder = DATA / basin
    mask = read(folder, "*district_mask.tif")[0] == 1
    count = np.zeros(mask.shape, np.uint8)
    for day in EVENTS[basin]:
        label = np.where(mask, read(folder, f"*label_{day}_orbit*.tif")[0], 255)
        count += clean_labels(label, read(folder, f"*optical_{day}.tif")[0]) == 1
    ax.imshow(count, cmap=ListedColormap(SHADES), norm=BoundaryNorm(np.arange(-.5, 6), 6),
              interpolation="nearest")
    ax.contour(np.arange(mask.shape[1])[::8], np.arange(mask.shape[0])[::8], mask[::8, ::8],
               [.5], colors=GREY, linewidths=.6)
    y = mask.shape[0] - 100
    ax.plot([60, 60 + 25000 / 30], [y, y], color="k", lw=2)
    ax.text(60 + 12500 / 30, y - 40, "25 km", ha="center", va="bottom")
    ax.axis("off")
    boxes = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=GREY, lw=.4) for c in SHADES]
    ax.legend(boxes, list("012345"), title="Events flooded, of five", ncols=6,
              loc="upper center", bbox_to_anchor=(.5, 0), handlelength=1.1, columnspacing=.8)


def bars(ax, x, value, low, high, **style):
    value, low, high = map(np.asarray, (value, low, high))
    ax.errorbar(x, value, yerr=[value - low, high - value], capsize=2.5, lw=1.4, ms=5.5, **style)


def main():
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.6, 5), layout="constrained")
    flood_map(ax, "ghaghara_rapti")
    fig.savefig(OUT / "fig1_flood_events.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    t = pd.read_csv(OUT / "ghaghara_rapti" / "baseline.csv")
    tests = ["Random", "Unseen year", "Unseen places", "Unseen place and year"]
    for (model, q), c, m, dx in zip(t.groupby("model", sort=False), (ORANGE, BLUE, GREY), "soD",
                                    (.12, 0, -.12)):
        bars(ax, [tests.index(s) + dx for s in q.test], q.PR_AUC, q.low95, q.high95,
             fmt=m, color=c, label=model)
    ax.set_xticks(range(4), ["Random", "Unseen\nyear", "Unseen\nplaces", "Unseen place\nand year"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("PR-AUC (95% interval)")
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(OUT / "fig4_type_of_test.png")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.1), sharey=True, sharex="col",
                             layout="constrained", width_ratios=[1, 1.6])
    for r, basin in enumerate(EVENTS):
        t = pd.read_csv(OUT / basin / "expert_value.csv")
        for c, (learner, title) in enumerate((("network", "network"), ("trees", "boosted trees"))):
            ax, q = axes[r, c], t[t.learner == learner]
            for kind, dx, colour, m, label in (("prior", -.09, BLUE, "o", "Published weights"),
                                               ("shuffled", .09, GREY, "^", "Shuffled weights")):
                k = f"{kind}-none"
                bars(ax, np.arange(len(q)) + dx, q[k], q[k + " low95"], q[k + " high95"],
                     fmt=m, color=colour, label=label)
            ax.axhline(0, color="#6B6B6B", lw=.8)
            ax.set_xticks(range(len(q)), [str(b).capitalize() for b in q.blocks])
            ax.set_title(f"{NAMES[basin]}: {title}", loc="left", fontsize=9)
        axes[r, 0].set_ylabel("Gain in PR-AUC")
    for ax in axes[1]:
        ax.set_xlabel("Labelled 20 km blocks for training")
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(OUT / "fig5_gain_two_basins.png")

    fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
    flood_map(ax, "kosi")
    fig.savefig(OUT / "fig7a_kosi_flood_events.png")
    print("Figures saved in", OUT)


if __name__ == "__main__":
    main()
