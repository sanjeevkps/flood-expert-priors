"""Draw the convolutional neural network with one real input patch (Figure 3)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import Basin
from network import load_patches

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "savefig.bbox": "standard",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
EDGE = "#333333"
CONV, POOL, FLAT, OUTPUT = "#9DBFE3", "#F3D9A4", "#D9D9D9", "#CFE6D6"
NAMES = ["HAND", "Relative height", "Elevation", "Slope", "Wetness index", "River distance",
         "Stream distance", "Drainage density", "Land cover"]
LOCATION = 26013          # a sampled location in Ghaghara-Rapti, flooded in four of five events

basin = Basin("ghaghara_rapti")
patch = load_patches(basin)[0][LOCATION].numpy()

fig = plt.figure(figsize=(7.2, 5.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 7.2)
ax.set_ylim(0, 5.5)
ax.axis("off")


def text(x, y, s, size=8, **k):
    k = {"ha": "center", "va": "center", "linespacing": 1.15, **k}
    ax.text(x, y, s, fontsize=size, **k)


def arrow(a, b, **k):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=.9, color=EDGE, shrinkA=0,
                                                    shrinkB=0, mutation_scale=9, **k))


def stack(x, y, size, layers, colour, gap=.055):
    """Overlapping squares that stand for a set of feature maps, centred on (x, y)."""
    off = gap * (layers - 1) / 2
    for i in range(layers):
        d = gap * i - off
        ax.add_patch(Rectangle((x - size / 2 - d, y - size / 2 + off - gap * i), size, size, fc=colour, ec=EDGE, lw=.6))
    return size / 2 + off


# (a) the nine input layers of one real location
text(.12, 5.33, "a", 11, weight="bold")
text(.32, 5.33, "Input: nine layers around one location (15 × 15 cells of 90 m, about 1.35 km)", 9, ha="left")
side, step = .66, .775
for i, name in enumerate(NAMES):
    x = .16 + i * step
    a = fig.add_axes([x / 7.2, 4.13 / 5.5, side / 7.2, side / 5.5])
    a.imshow(patch[i], cmap="cividis", vmin=-2.5, vmax=2.5, interpolation="nearest")
    a.plot(7, 7, "s", ms=3.6, mfc="none", mec="white", mew=1.6)
    a.plot(7, 7, "s", ms=3.6, mfc="none", mec="#C00000", mew=.8)
    a.set_xticks([])
    a.set_yticks([])
    text(x + side / 2, 4.97, name.replace(" ", "\n"), 8)
bar = fig.add_axes([4.75 / 7.2, 3.86 / 5.5, 1.1 / 7.2, .09 / 5.5])
bar.imshow([[i for i in range(256)]], aspect="auto", cmap="cividis")
bar.set_xticks([])
bar.set_yticks([])
text(4.70, 3.905, "Scaled value:  low", 8, ha="right")
text(5.90, 3.905, "high", 8, ha="left")
ax.plot(.24, 3.905, "s", ms=4.5, mfc="none", mec="#C00000", mew=1)
text(.36, 3.905, "Location to be predicted", 8, ha="left")

# (b) the network
text(.12, 3.50, "b", 11, weight="bold")
text(.32, 3.50, "Network: the surroundings and the location itself are read together", 9, ha="left")
y = 2.35
blocks = [(.62, .86, 5, "#FFFFFF", "Input", "9 × 15 × 15"),
          (1.90, .86, 6, CONV, "Convolution 1\n3 × 3, ReLU", "24 × 15 × 15"),
          (3.02, .50, 6, POOL, "Max pooling\n2 × 2", "24 × 7 × 7"),
          (3.98, .50, 8, CONV, "Convolution 2\n3 × 3, ReLU", "48 × 7 × 7"),
          (4.94, .28, 8, POOL, "Max pooling\n2 × 2", "48 × 3 × 3"),
          (5.86, .12, 9, CONV, "Convolution 3\n3 × 3, ReLU", "64 × 1 × 1")]
ends = []
for x, size, layers, colour, name, shape in blocks:
    half = stack(x, y, size, layers, colour)
    ends.append((x - half, x + half))
    text(x, 3.12, name)
    text(x, 1.62, shape)
for (_, a), (b, _) in zip(ends[:-1], ends[1:]):
    arrow((a + .04, y), (b - .04, y))

yb, h = .72, .56


def box(x, w, s, colour):
    ax.add_patch(FancyBboxPatch((x - w / 2, yb - h / 2), w, h, lw=.8, ec=EDGE, fc=colour,
                                boxstyle="round,pad=0,rounding_size=.05"))
    text(x, yb, s)


box(5.98, 1.62, "Join: 64 filter values +\n9 centre values = 73", FLAT)
box(4.24, 1.26, "Dense layer: 64,\nReLU, dropout 0.2", FLAT)
box(2.78, 1.06, "Learned\ndeviation $f$", OUTPUT)
box(1.02, 1.62, "Flood probability $p$:\nlogit $p$ = logit $q$ + $f$", OUTPUT)
arrow((5.17, yb), (4.87, yb))
arrow((3.61, yb), (3.31, yb))
arrow((2.25, yb), (1.83, yb))
ax.plot([6.20, 6.62, 6.62], [y, y, 1.3], color=EDGE, lw=.9)
arrow((6.62, 1.3), (6.62, yb + h / 2))
# centre values skip the convolutions
ax.plot([.62, .62, 5.60], [1.50, 1.26, 1.26], color="#C00000", lw=1, ls=(0, (4, 2)))
ax.annotate("", xy=(5.60, yb + h / 2), xytext=(5.60, 1.27),
            arrowprops=dict(arrowstyle="-|>", lw=1, color="#C00000", shrinkA=0, shrinkB=0, mutation_scale=9))
text(3.1, 1.37, "Nine values at the centre cell skip the convolutions", 8, color="#A00000")
text(.21, .24, "$q$: expert prior from 11 published AHP weight sets", 8, ha="left")

if __name__ == "__main__":
    fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fig3_cnn.png", dpi=400)
