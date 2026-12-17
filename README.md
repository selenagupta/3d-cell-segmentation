# 3D cell segmentation

3D cell segmentation of two-color Zeiss `.czi` z-stacks in Python, followed by surface meshes, Blender renders, and contact angles of a touching cell pair measured on 2D cross-sections.

![Raw two-color slices next to the color-coded segmentation](docs/example_preview.png)

## Pipeline

```
.czi z-stack ──► segment_3d.py ──► 3D label image + per-cell table (two-color class)
             ──► mesh_3d.py ────► one closed surface mesh per cell (STL, OBJ)
             ──► blender/render_cells.py ──► 3D renders
             ──► angles_3d.py ──► one cell pair: two cross-sections, 8 angles, contact-face curvature
```

## Setup

```bash
poetry install            # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
poetry run pytest         # 13 tests on synthetic cells with known geometry
pip install bpy           # only for the Blender renders, or run them inside Blender
```

Python 3.12 or newer (`czifile` needs it).

## 1. Segmentation (`segment_3d.py`)

1. **Load**: reads the two fluorescence channels and the voxel size from the CZI metadata. For raw Airyscan files, the *AiryScan Sum* channels are used automatically.
2. **Combine**: matches the brightness of both membrane channels and merges them, so cells labeled in either color are found.
3. **Segment cells**:
   - Outlines the tissue from the membrane network.
   - Places one seed per cell at minima of the smoothed membrane signal.
   - Grows cells with a 3D watershed. A competing background seed takes the out-of-focus haze outside the outermost membrane.
4. **Classify**: scores each cell by the fraction of its own membrane that is labeled in each channel. The comparison is against the local surroundings, so it holds up with depth. Each cell gets a code: `1` = channel A only, `2` = channel B only, `3` = both, `4` = neither.
5. **Per-channel objects**: also thresholds each channel on its own into 3D connected objects.

```bash
python segment_3d.py path/to/file.czi -o results
python view_3d.py results/<name>_cell_labels.tif results/<name>_cells.csv   # interactive HTML viewer
```

Channels are picked by their display color in ZEN (`--channels magenta green` by default). Run `segment_3d.py -h` to see every parameter.

| File | Contents |
|---|---|
| `<name>_cells.csv` | One row per cell: volume (µm³), centroid (µm), membrane signal and labeled fraction per channel, class |
| `<name>_cell_labels.tif` | 3D label image, one integer per cell (ImageJ TIFF with µm scale) |
| `<name>_cell_classes.tif` | Cells painted with their class code (1–4) |
| `<name>_<color>_objects.tif/.csv` | Each channel segmented on its own into 3D objects |
| `<name>_overview.tif` | Both raw channels plus labels and classes as one ZCYX stack for Fiji / napari |
| `<name>_preview.png` | Raw vs. segmentation at three z-planes and one XZ section |
| `<name>_3d.html` | Interactive 3D mesh viewer (from `view_3d.py`) |

### Tuning

| Symptom | Parameter |
|---|---|
| Neighboring cells merged | lower `--seed-h` (default 0.1) or `--seed-smooth` (1.0 µm) |
| Single cells split in pieces | raise `--seed-h` or `--seed-smooth` |
| Tissue outline too loose / tight | `--tissue-factor` (0.35 × Otsu), `--tissue-close` (3 µm) |
| Haze at the surface kept as cells | raise `--rim` (3 µm) |
| Too many / too few positive cells | `--positive-fraction A B` (0.3 0.45), `--contrast` (1.3) |

Neighboring cells share a membrane, so a cell next to a labeled cell picks up some signal on that shared face. That is why the positive fraction is set above ~0.3.

### Runs

| Stack | Size (z × y × x) | Cells | magenta only / green only / neither | Time | Peak memory |
|---|---|---|---|---|---|
| Tuning stack | 231 × 512 × 512 | 122 | 105 / 8 / 9 | 197 s | 5.3 GB |
| Test stack (defaults not retuned) | 245 × 512 × 512 | 82 | 76 / 3 / 3 | 179 s | 5.6 GB |

Both are raw Airyscan stacks with 0.21 × 0.21 × 0.29 µm voxels, a magenta membrane marker on all cells and green on a subset. Times exclude reading the .czi and are on a 4-core cloud VM (an earlier run of the tuning stack took about 2.5 min and 2.7 GB). The tuning stack's result is identical to the preview above. Neither the cells nor the color calls were checked against hand-labeled cells. On the test stack, one label is unusually large (7,700 µm³, likely two merged cells), and dim cells deep in the stack drop out. Exporting the *processed* Airyscan image from ZEN gives sharper membranes and should improve the segmentation. The script reads those files too.

## 2. Cell meshes (`mesh_3d.py`)

```bash
python mesh_3d.py results/<name>_cell_labels.tif results/<name>_cells.csv -o results/<name>_meshes
```

- Marching cubes on each cell's label at full resolution, with a one-voxel pad so every surface closes.
- Taubin smoothing (300 iterations by default) removes the voxel staircase without shrinking the cell. On the tuning stack, mesh volume matches the voxel count to 0.15 % (median, 1.3 % worst), all 122 meshes are watertight, and meshing takes 43 s.
- Coordinates are in µm with axes x, y, z, so meshes import into Blender at true scale and orientation.
- Writes `cell_<id>.stl` per cell, `cells.obj` with every cell as its own named object (`cell_012_green_only`), and `meshes.csv` with sizes and the volume check.

## 3. Blender renders (`blender/render_cells.py`)

```bash
python blender/render_cells.py results/<name>_meshes/cells.obj -o results/<name>_render.png
python blender/render_cells.py results/pair_87_111_cell_*.stl --frame results/pair_87_111_frame.json -o results/pair_87_111.png
```

Headless Cycles render, cells colored by class. With `--frame` (written by `angles_3d.py`), it renders the pair face-on to each cutting plane with the pair axis left to right, which gives the 3D views that match the 2D cross-sections. `--blend` also saves the scene for interactive work. It runs with the `bpy` module or inside Blender (`blender -b -P blender/render_cells.py -- <args>`).

## 4. Cell pair angles and contact-face curvature (`angles_3d.py`)

```bash
python angles_3d.py results/1_cell_labels.tif --pair 87 111
python angles_3d.py results/11_cell_labels.tif --pair 55+67 62    # 55+67: one cell the segmentation split in two
```

Everything is measured on 2D cell outlines in two cross-sections of the pair's meshes.

**Cutting planes.** Both planes pass through the center of the contact face and contain its normal, the axis from one cell to the other. A plane that contains this axis crosses the rim of the contact face at a right angle, so the angles there are not skewed by an oblique cut. The two planes differ in the second direction they contain:

- **thin plane**: the pair's thinnest direction across the axis, like a sagittal view of a flat doublet.
- **wide plane**: its widest direction, like a dorsal view.

The face normal and both directions come from principal axes of the label voxels, so placing the planes needs no hand step.

**In each plane (8 angles across both planes: per plane, the top and bottom junctions and both tips):**

| Measurement | Where | How |
|---|---|---|
| Junction angles, top and bottom | where the contact face meets the outer outline | Three branches leave the junction: the contact face and each cell's free outline. Each gets a quadratic fit 0.5–5 µm from the corner. The angles are taken between tangents at the junction. The reported angle is the one inside each cell, between the contact face and that cell's free outline. The angle outside the pair (between the two free outlines) is also in the CSV. The three add up to 360°. |
| Tip angles, one per cell | each cell's outermost point along the pair axis | Angle between the outline's two sides, inside the cell. A rounded end gives about 180°. |
| Contact-face curvature | the cell:cell boundary between the junctions | Circle fit: radius (µm), curvature (1/µm), arc angle (°), and which cell it bulges into. A face bulges away from the cell with the higher pressure. |

The first 0.5 µm next to each corner is left out of the fits, because the voxel grid and smoothing round it off.

**Outputs:** `pair_<i>_<j>_angles.csv` (one row per plane, including the inside angles, closure error and branch radii), `pair_<i>_<j>_sections.png` (both outlines with every tangent, angle and the fitted face drawn on), the two meshes as STL, and `pair_<i>_<j>_frame.json` (origin and axes of the cut) for the Blender views.

### Accuracy on synthetic pairs

`benchmarks/angle_accuracy.py` voxelizes pairs with known geometry at the stacks' voxel size (0.29 × 0.21 × 0.21 µm), meshes them and measures them with the defaults. Raw results are in `benchmarks/results/angle_accuracy.csv`.

| Quantity | Test shapes | n | Mean abs. error | Max abs. error | Bias |
|---|---|---|---|---|---|
| Junction angle, outside | two spheres pressed together, flat face, outside angle 58–151° (5 cases) | 20 | 2.7° | 10.5° | −2.3° |
| Junction angle, inside each cell | same | 40 | 1.7° | 5.6° | +1.1° |
| Tip angle | wedge-shaped ends, 90°, 120°, 140° | 6 | 1.0° | 1.7° | −0.5° |
| Contact-face radius | spherical face, R = 12 µm | 2 | 0.06 µm | 0.09 µm | |

How the defaults were chosen, on the same shapes:

- **Smoothing.** With 100 Taubin iterations, the z-staircase left on the meshes biased angles in planes containing z (mean error 3.2°, worst 12°). 300 iterations brought that to 2.6° and 10.5° without changing volumes.
- **Tangent model.** A circle fit overfit short, nearly straight sides (tip errors up to 98°). A quadratic fit kept all tip errors under 2°.

**Limits.** Errors are largest for small cells (6 µm radius) and in planes that contain the z axis, where voxels are coarsest (0.29 µm, and the optical resolution is coarser still). Smoothing rounds sharp notches a little, so outside angles read about 2° low on average. Real outlines are rougher than these shapes, and the result depends on the segmentation, so check `_sections.png` before using a number.

## Tests

```bash
poetry run pytest
```

Tests cover junction angles on three doublets, tip angles on wedges, the curvature radius and bulge direction of a curved face, the pair axis and plane directions, mesh closure, orientation and volume, mesh axis order, and merging split cells.
