"""Draw the start-to-end flowchart of the method (Figure 2)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
EDGE = "#333333"
DATA, STEP, CHOICE, RESULT, ENDS = "#E8F0FA", "#FFFFFF", "#FFF3D6", "#E6F3EA", "#E3E3E3"
SIZE = 8.6
fig, ax = plt.subplots(figsize=(6.6, 8.9))
ax.set_xlim(0, 12)
ax.set_ylim(0, 16.2)
ax.axis("off")


def text(x, y, s, **k):
    ax.text(x, y, s, ha="center", va="center", fontsize=SIZE, linespacing=1.12, **k)


def box(x, y, w, h, s, colour=STEP):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, lw=.9, ec=EDGE, fc=colour,
                                boxstyle="round,pad=0,rounding_size=.08"))
    text(x, y, s)


def slanted(x, y, w, h, s):
    k = .2
    ax.add_patch(Polygon([(x - w / 2 + k, y + h / 2), (x + w / 2, y + h / 2),
                          (x + w / 2 - k, y - h / 2), (x - w / 2, y - h / 2)],
                         lw=.9, ec=EDGE, fc=DATA))
    text(x, y, s)


def diamond(x, y, w, h, s):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                         lw=.9, ec=EDGE, fc=CHOICE))
    text(x, y, s)


def oval(x, y, s):
    ax.add_patch(Ellipse((x, y), 1.9, .62, lw=1.1, ec=EDGE, fc=ENDS))
    text(x, y, s, weight="bold")


def line(*points, head=True):
    xs, ys = zip(*points)
    if head:
        ax.plot(xs[:-1], ys[:-1], color=EDGE, lw=.9, solid_capstyle="butt")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", lw=.9, color=EDGE, shrinkA=0, shrinkB=0,
                                    mutation_scale=9))
    else:
        ax.plot(xs, ys, color=EDGE, lw=.9)


def note(x, y, s):
    ax.text(x, y, s, ha="center", va="center", fontsize=SIZE, style="italic")


S1, S2, FAC, EXP, MID = 2.75, 5.0, 7.45, 10.2, 6.0

oval(MID, 15.8, "Start")
line((MID, 15.49), (MID, 15.22), head=False)
line((S1, 15.22), (EXP, 15.22), head=False)
for x, s in ((S1, "Sentinel-1 radar,\n2017–2025"), (S2, "Sentinel-2 optical,\nwithin 3 days"),
             (FAC, "Terrain, rivers,\nland cover"), (EXP, "11 published AHP\nweight sets")):
    line((x, 15.22), (x, 14.98))
    slanted(x, 14.63, 2.15, .7, s)

# flood labels
line((S1, 14.28), (S1, 14.03))
diamond(S1, 13.3, 3.1, 1.46, "At least 6%\nflooded on two tracks\nin five days?")
box(.72, 12.1, 1.3, .62, "Date not\nused")
line((S1 - 1.55, 13.3), (.72, 13.3), (.72, 12.41))
note(1.0, 13.48, "No")
line((S1, 12.57), (S1, 12.26))
note(S1 + .32, 12.44, "Yes")
box(S1, 11.93, 2.5, .66, "Label pixels: flooded,\ndry or uncertain")
box(3.85, 10.93, 4.4, .62, "Remove labels that a clear\noptical image contradicts")
line((S1, 11.6), (S1, 11.24))
line((S2, 14.28), (S2, 11.24))

# factors and expert map
line((FAC, 14.28), (FAC, 13.7))
box(FAC, 13.37, 2.25, .66, "Nine mapped\nfactors at 30 m")
line((FAC, 13.04), (FAC, 12.41))
box(FAC, 12.08, 2.25, .66, "Flood-proneness\n$u_i$ from 0 to 1")
line((EXP, 14.28), (EXP, 13.7))
box(EXP, 13.37, 2.5, .66, "Rescale each set\nto sum to one")
line((EXP, 13.04), (EXP, 12.41))
box(EXP, 12.08, 2.5, .66, "Weighted score $s_k$\nfor each set")
line((FAC + 1.125, 12.08), (EXP - 1.25, 12.08))
line((EXP, 11.75), (EXP, 11.3))
box(EXP, 10.93, 2.9, .74, "Expert map: mean $m$ and\ndisagreement $v$")

# sampling and training
box(MID, 9.93, 6.6, .62, "Sample every 450 m; group into 20 km blocks and five folds")
line((3.85, 10.62), (3.85, 10.24))
line((FAC, 11.75), (FAC, 10.24))
line((MID, 9.62), (MID, 9.35))
box(MID, 9.04, 6.6, .62, "Withhold one fold and one flood year; pick training blocks\n"
                         "(1, 2, 4, 8, 16 or all) from the rest")
line((MID, 8.73), (MID, 8.46))
box(MID, 8.15, 6.6, .62, "Set the starting log-odds: constant, expert map or\nshuffled-weight map")
line((EXP, 10.56), (EXP, 8.15), (MID + 3.3, 8.15))
line((MID, 7.84), (MID, 7.66), head=False)
line((4.2, 7.66), (7.8, 7.66), head=False)
for x, s in ((4.2, "XGBoost: 100 rounds,\ntrees of depth 4"),
             (7.8, "CNN: three convolution\nlayers, 15 × 15 patches")):
    line((x, 7.66), (x, 7.44))
    box(x, 7.11, 3.0, .66, s)
    line((x, 6.78), (x, 6.6), head=False)
line((4.2, 6.6), (7.8, 6.6), head=False)
line((MID, 6.6), (MID, 6.38))
box(MID, 6.07, 6.6, .62, "Predict the withheld blocks in the withheld year")
line((MID, 5.76), (MID, 5.5))
diamond(MID, 4.86, 3.7, 1.28, "All folds and\nrepeats done?")
line((MID - 1.85, 4.86), (1.55, 4.86), (1.55, 9.04), (MID - 3.3, 9.04))
note(3.6, 5.04, "No")

# results
line((MID, 4.22), (MID, 4.0), head=False)
note(MID + .33, 4.12, "Yes")
line((3.75, 4.0), (8.25, 4.0), head=False)
for x, s in ((3.75, "PR-AUC and gain, with 95%\nblock-bootstrap intervals"),
             (8.25, "Conformal coverage of flooded\nand dry land")):
    line((x, 4.0), (x, 3.77))
    box(x, 3.44, 4.1, .66, s, RESULT)
    line((x, 3.11), (x, 2.92), head=False)
line((3.75, 2.92), (8.25, 2.92), head=False)
line((MID, 2.92), (MID, 2.7))
diamond(MID, 2.1, 3.7, 1.2, "Kosi basin\ntested?")
box(10.2, 2.1, 2.9, 1.0, "Repeat in Kosi with\nrules fixed; also apply the\nfirst basin's models")
line((MID + 1.85, 2.1), (8.75, 2.1))
note(8.25, 2.28, "No")
line((11.65, 2.1), (11.88, 2.1), (11.88, 15.22), (EXP, 15.22), head=False)
line((11.88, 15.22), (11.2, 15.22))
line((MID, 1.5), (MID, .72))
note(MID + .33, 1.18, "Yes")
oval(MID, .41, "End")

fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fig2_flowchart.png", dpi=400)
