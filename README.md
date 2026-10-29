# 3D cell segmentation

3D cell segmentation of two-color Zeiss `.czi` z-stacks in Python. Every cell is segmented from its membrane signal and given a color code by which marker labels its membrane.

![Raw two-color slices next to the color-coded segmentation](docs/example_preview.png)

## What it does

1. **Load**: reads the two fluorescence channels and the voxel size from the CZI metadata. For raw Airyscan files, the *AiryScan Sum* channels are used automatically.
2. **Combine**: matches the brightness of both membrane channels and merges them, so cells labeled in either color are found.
3. **Segment cells**:
   - Outlines the tissue from the membrane network.
   - Places one seed per cell at minima of the smoothed membrane signal.
   - Grows cells with a 3D watershed. A competing background seed takes the out-of-focus haze outside the outermost membrane.
4. **Classify**: scores each cell by the fraction of its own membrane that is labeled in each channel. The comparison is against the local surroundings, so it holds up with depth. Each cell gets a code: `1` = channel A only, `2` = channel B only, `3` = both, `4` = neither.
5. **Per-channel objects**: also thresholds each channel on its own into 3D connected objects.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
.venv/bin/python segment_3d.py path/to/file.czi -o results
.venv/bin/python view_3d.py results/<name>_cell_labels.tif results/<name>_cells.csv
```

Channels are picked by their display color in ZEN (`--channels magenta green` by default). Run `segment_3d.py -h` to see every parameter.

### Outputs

| File | Contents |
|---|---|
| `<name>_cells.csv` | One row per cell: volume (µm³), centroid (µm), membrane signal and labeled fraction per channel, class |
| `<name>_cell_labels.tif` | 3D label image, one integer per cell (ImageJ TIFF with µm scale) |
| `<name>_cell_classes.tif` | Cells painted with their class code (1–4) |
| `<name>_<color>_objects.tif/.csv` | Each channel segmented on its own into 3D objects |
| `<name>_overview.tif` | Both raw channels plus labels and classes as one ZCYX stack for Fiji / napari |
| `<name>_preview.png` | Raw vs. segmentation at three z-planes and one XZ section |
| `<name>_3d.html` | Interactive 3D mesh viewer (from `view_3d.py`) |

## Tuning

| Symptom | Parameter |
|---|---|
| Neighboring cells merged | lower `--seed-h` (default 0.1) or `--seed-smooth` (1.0 µm) |
| Single cells split in pieces | raise `--seed-h` or `--seed-smooth` |
| Tissue outline too loose / tight | `--tissue-factor` (0.35 × Otsu), `--tissue-close` (3 µm) |
| Haze at the surface kept as cells | raise `--rim` (3 µm) |
| Too many / too few positive cells | `--positive-fraction A B` (0.3 0.45), `--contrast` (1.3) |

Neighboring cells share a membrane, so a cell next to a labeled cell picks up some signal on that shared face. That is why the positive fraction is set above ~0.3.

## Notes

- Defaults were tuned on a 512 × 512 × 231 Airyscan stack (0.21 × 0.21 × 0.29 µm voxels) with a magenta membrane marker on all cells and green on a subset. Neither the cells nor the color calls were checked against hand-labeled cells.
- Exporting the *processed* Airyscan image from ZEN gives sharper membranes and should improve the segmentation. The script reads those files too.
- Runs in ~2.5 min with ~2.7 GB peak memory on that stack.
