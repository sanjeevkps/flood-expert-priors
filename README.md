# AHP-guided XGBoost and CNN models for flood susceptibility mapping

Code, flood labels and results for the study of label scarcity, cross-basin transfer and
conformal uncertainty in the Ghaghara–Rapti and Kosi floodplains, India.

**Authors:** Sanjeev Kumar Prasad, Tripti Sharma, Priya Mishra
**Contact:** Sanjeev Kumar Prasad, Galgotias University
**Paper:** in preparation. The link will be added after publication.

![Flowchart of the method](figures/fig2_flowchart.png)

![How the CNN is used](figures/fig3_cnn.png)

## Main results

| Question | Ghaghara–Rapti | Kosi |
| --- | --- | --- |
| How much does random testing overstate PR-AUC? | 0.21 | 0.19 |
| Gain in CNN PR-AUC from expert weights, 1 labelled block | 0.07 | 0.08 |
| Same, 4 labelled blocks | 0.08 | none (−0.003) |
| Same, all blocks | none (−0.005) | none (−0.007) |
| Flooded land covered by ordinary conformal sets (target 90%) | 34% | 38% |
| Flooded land covered by class-wise sets | 90% | 88% |

A CNN trained only on Ghaghara–Rapti scored 0.55 in Kosi. One trained on all Kosi blocks scored 0.56.

## Folders

| Folder | Contents |
| --- | --- |
| `earth_engine/` | Google Earth Engine scripts that made the labels and layers |
| `src/` | Python code for the models, tests and figures |
| `data/` | Flood labels, optical classes, published weights and model inputs |
| `results/` | Result tables made by the code |
| `figures/` | Figures used in the paper |

## How to run

The code was tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt

python src/run_baseline.py  --basin kosi     # random points against unseen places and years
python src/run_trees.py     --basin kosi     # expert weights with XGBoost
python src/run_network.py   --basin kosi     # expert weights with the CNN
python src/run_conformal.py --basin kosi     # coverage of flooded and dry land
python src/summarise.py     --basin kosi     # gains with 95% intervals
```

Repeat with `--basin ghaghara_rapti`. Then run:

```bash
python src/run_cross_basin.py                # train in Ghaghara–Rapti, test in Kosi
python src/make_figures.py
python src/draw_cnn.py                       # structure of the CNN
```

New results are saved in `outputs/`. On two processor cores and without a graphics card, the trees
take several minutes per basin and the CNN can take an hour or more. For a short test of the CNN, run
`run_trees.py --sizes 1 --repeats 1` and then `run_network.py --quick`.

### Starting from the satellite data

This is only needed to rebuild the inputs in `data/processed/`.

1. Paste the scripts in `earth_engine/` into the
   [Earth Engine Code Editor](https://code.earthengine.google.com) and run them in order.
   Scripts 01–04 cover Ghaghara–Rapti and script 05 covers Kosi. Script 06 only repeats Kosi exports.
2. Download the exported files into one folder per basin.
3. Run `python src/prepare.py --basin kosi --rasters path/to/folder`.

The elevation, HAND and upstream-area layers are not stored here because of their size.

## Data

**Flood labels** (`label_*.tif`, 30 m): 1 flooded, 0 dry, 2 uncertain, 255 no data. In some
Ghaghara–Rapti files, check land outside the districts with `district_mask.tif`.

**Optical classes** (`optical_*.tif`): 3 × wetness class + greenness class, 255 no clear image.
Wetness is MNDWI ≤ 0, 0–0.2 or > 0.2. Greenness is NDVI < 0.2, 0.2–0.4 or ≥ 0.4.

**`published_expert_weights.csv`**: weights as printed in the source studies, before rescaling to
sum to one. A factor that a study did not use, or that is not mapped here, is left out or zero.

**`processed/*_samples.npz`**: `X` eight factors (HAND, local relative height, elevation, slope,
TWI, distance to large river, distance to stream, drainage density), `Y` labels for five events,
`U` flood-proneness values from 0 to 1, `W` rescaled weights, `rr` and `cc` grid row and column.

**`processed/*_grids90.npz`**: the nine layers averaged to 90 m for the CNN.

### Known limits

- The 20 August 2017 Kosi label could not be checked, because no clear optical image existed.
- Labels show water at the time of the satellite pass, not the greatest extent of the flood.
- CNN results can differ slightly between computers.
- Intervals in `results/` use 1,000 resamples for both basins. Some intervals in the paper used
  200 to 400, so they can differ slightly. The main values are the same.
- `make_figures.py` does not redraw the probability maps of Figure 6.

## Sources and terms

The layers are derived from Copernicus Sentinel-1 and Sentinel-2 data, the Copernicus DEM,
MERIT Hydro, ESA WorldCover 2021, JRC Global Surface Water and FAO GAUL. Their own terms apply to
the derived files in `data/`, and some limit commercial use. Please cite the original products,
which are listed in the paper.

## Use of AI tools

Claude (Anthropic) was used to write code and to help with the analysis.
