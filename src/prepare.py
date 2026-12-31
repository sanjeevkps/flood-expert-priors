"""Build data/processed/ from the rasters exported by the Earth Engine scripts.

Only needed to repeat the preparation: the processed files are in the repository.
Put the exported GeoTIFFs of one basin in one folder (elevation, HAND, upstream
area, land cover, district mask, labels and optical classes) and run:

    python src/prepare.py --basin kosi --rasters path/to/folder
"""
import argparse
import os
from pathlib import Path

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from common import DATA, EVENTS, LAND_COVER_UTILITY, NODATA

Image.MAX_IMAGE_PIXELS = None


def read(folder, pattern):
    path = sorted(Path(folder).glob(pattern))[-1]
    with Image.open(path) as im:
        tie = im.tag_v2[33922]
        mode = im.mode
        a = np.array(im) if mode in ("L", "P") else cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return a, (tie[3], tie[4])


def clean_labels(label, optical):
    """Remove labels that a clear Sentinel-2 image within three days contradicts."""
    clear = optical < 9
    wet, dry = clear & (optical >= 3), clear & (optical < 3)
    y = np.full(label.shape, NODATA, np.uint8)
    y[(label == 1) & ~dry] = 1
    y[(label == 0) & ~wet] = 0
    return y


def distance_km(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * .03


def main(basin, folder):
    mask, origin = read(folder, "*district_mask.tif")
    mask = mask == 1
    labels = {}
    for day in EVENTS[basin]:
        lab, _ = read(folder, f"*label_{day}_orbit*.tif")
        opt, _ = read(folder, f"*optical_{day}.tif")
        labels[day] = (np.where(mask, lab, NODATA).astype(np.uint8), opt)
    cleaned = {d: clean_labels(*lo) for d, lo in labels.items()}

    elev, corner = read(folder, "*elevation_dm.tif")
    hand, _ = read(folder, "*hand_dm.tif")
    upa, _ = read(folder, "*upstream_area.tif")
    cover, _ = read(folder, "*landcover_2021.tif")
    E = elev.astype(np.float32) / 10
    if (elev == -32768).any():
        E[elev == -32768] = np.nanmedian(E[elev != -32768])
    H = np.where(hand == -32768, np.nan, hand / 10).astype(np.float32)
    gy, gx = np.gradient(cv2.blur(E, (5, 5)), 30.)
    slope = np.hypot(gx, gy)
    twi = np.log(np.maximum(upa, .0081) * 1e6 / 90 / np.maximum(slope, .001))
    density = cv2.boxFilter((upa >= 10).astype(np.float32), -1, (101, 101)) * 1000 / 90
    layers = [H, E - cv2.blur(E, (67, 67)), E, slope, twi,
              distance_km(upa >= 500), distance_km(upa >= 10), density]
    r0, c0 = round((corner[1] - origin[1]) / 30), round((origin[0] - corner[0]) / 30)
    window = np.s_[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
    layers = [a[window].astype(np.float32) for a in layers]
    cover = cover[window]

    if basin == "ghaghara_rapti":
        inside = labels[EVENTS[basin][0]][0] < NODATA
    else:
        inside = np.any([lo[0] < NODATA for lo in labels.values()], 0)
    rr, cc = [a.ravel() for a in np.meshgrid(np.arange(7, mask.shape[0], 15),
                                             np.arange(7, mask.shape[1], 15), indexing="ij")]
    keep = inside[rr, cc]
    rr, cc = rr[keep], cc[keep]
    X = np.nan_to_num(np.column_stack([a[rr, cc] for a in layers]), nan=0.)
    Y = np.column_stack([cleaned[d][rr, cc] for d in EVENTS[basin]])
    weights = pd.read_csv(DATA / "published_expert_weights.csv")
    W = weights[["Elevation", "Slope", "River distance", "Drainage density", "TWI",
                 "Land cover", "HAND"]].to_numpy(float)
    W = W / W.sum(1, keepdims=True)
    rank = lambda a: pd.Series(a).rank(pct=True).values
    lcu = pd.Series(cover[rr, cc]).map(LAND_COVER_UTILITY).fillna(.5).values
    U = np.column_stack([1 - rank(X[:, 2]), 1 - rank(X[:, 3]), 1 - rank(X[:, 5]),
                         rank(X[:, 7]), rank(X[:, 4]), lcu, 1 - rank(X[:, 0])])
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{basin}_samples.npz", X=X, Y=Y, U=U, W=W, rr=rr, cc=cc)

    # 90 m grids for the network, before scaling
    lut = np.full(256, .5, np.float32)
    for k, u in LAND_COVER_UTILITY.items():
        lut[k] = u
    h, w = mask.shape[0] // 3, mask.shape[1] // 3
    grids = []
    for i, a in enumerate([np.nan_to_num(a, nan=0.) for a in layers] + [lut[cover]]):
        a = a.astype(np.float32)
        if i in (0, 5, 6):
            a = np.log1p(np.clip(a, 0, None))
        if i == 3:
            a = np.sqrt(np.clip(a, 0, None))
        grids.append(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA))
    inside90 = cv2.resize(inside.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    # keep only what the 15 x 15 patches can see
    near = cv2.dilate(mask.astype(np.uint8)[::3, ::3][:h, :w], np.ones((25, 25), np.uint8)) > 0
    grids = np.stack([np.where(near, a, 0) for a in grids]).astype(np.float16)
    np.savez_compressed(out / f"{basin}_grids90.npz", grids=grids, inside=inside90)
    print(basin, "locations", len(rr), "samples", int((Y < NODATA).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--basin", required=True, choices=list(EVENTS))
    ap.add_argument("--rasters", required=True)
    a = ap.parse_args()
    main(a.basin, a.rasters)
