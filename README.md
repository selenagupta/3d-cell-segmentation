# 3D cell segmentation

3D segmentation of two-color Zeiss `.czi` z-stacks in Python (intensity thresholds, binary morphology and seeded 3D watershed), followed by surface meshes, Blender renders, the contact angles and contact-face curvature of touching cell pairs, measured on 2D cross-sections, and the relative surface tensions and pressures that those shapes imply. Time-lapses are segmented one time point at a time; the tracking is in [cell-tracking](https://github.com/selenagupta/cell-tracking).

One pipeline, two kinds of data: a dense tissue where both colors mark membranes, and separate cell pairs where one color marks membranes and the other marks small proteins.

| | Dense tissue (`1.czi`) | Two cell pairs (double-pair stack) |
|---|---|---|
| Sample | about 120 tightly packed cells | two touching cell pairs (z 1–120 and z 130–200), attached to non-migratory cells that show how the animal is oriented |
| Magenta channel | membranes of every cell | membranes, used for the cell contacts |
| Green channel | membranes of a subset of cells | small proteins, seen as bright spots |
| Acquisition | raw Airyscan, 8-bit, 231 × 512 × 512, 0.29 × 0.21 × 0.21 µm voxels | processed Airyscan, 16-bit, 200 × 488 × 488, 0.24 × 0.14 × 0.14 µm voxels |
| Command | `segment_3d.py 1.czi` | `segment_3d.py double_pair.czi --membrane magenta --spots green` |
| Result | 122 cells: 105 magenta only, 8 green only, 9 neither | 7 cells: both pairs and the non-migratory cells, with the boundary inside each pair corrected from a hand tracing; 651 green spots assigned to cells |
| Measured pair | cells 87 + 111 | cells 4 + 3 and cells 7 + 6 |

The image files are not in the repository (4.0 GB and 191 MB).

## Pipeline

```
.czi z-stack ──► segment_3d.py ──► 3D label image + per-cell table (class, spot counts)
             ──► mesh_3d.py ────► one closed surface mesh per cell (STL, OBJ)
             ──► blender/render_cells.py ──► 3D renders
             ──► angles_3d.py ──► one cell pair: two cross-sections, 8 angles, contact-face curvature
                 ──► forces_3d.py ──► relative surface tensions and pressures of the pair
                 ──► fiji/pair_angles.ijm ──► the same 2D measurements in Fiji, on exported sections
time-lapse ──► segment_3d.py --time all ──► one label volume per time point, for cell-tracking
```

## Example 1: dense tissue, both channels mark membranes

![Raw two-color slices next to the color-coded segmentation](docs/example_preview.png)

Both channels are merged into one membrane image, every cell is segmented, and each cell is classified by how much of its own membrane is labeled in each color.

![All 122 cells rendered in Blender, colored by class](docs/tissue_render.png)

The touching green pair, cells 87 and 111, cut through the middle of their contact face. The outlines are drawn over the green membrane image in the same plane.

![Green pair: Blender views and cross-sections with angles](docs/tissue_pair_angles.png)

| Plane | Top junction, inside 87 / 111 | Bottom junction, inside 87 / 111 | Tip 87 / 111 | Contact face |
|---|---|---|---|---|
| thin (sagittal-like) | 80° / 135° | 50° / 141° | 61° / 133° | nearly flat: bows 0.4 µm over 8.8 µm (R ≈ 63 µm), toward 87 |
| wide (dorsal-like) | 116° / 167° | 179° / 136° | 160° / 62° | nearly flat: bows 0.2 µm over 10.5 µm (R ≈ 83 µm), toward 111 |

## Example 2: two cell pairs, membranes plus small proteins

With `--membrane magenta` the cells are cut from the membrane channel alone, so the green channel is free for a second measurement: `--spots green` finds the small bright spots and counts them per cell.

The watershed found every cell but put the boundary inside each pair in the wrong place. In pair 1 it was tilted 42° from the real boundary and lay a median 2.6 µm (thin plane) and 5.1 µm (wide plane) away from it. So the boundary was traced by hand on two cross-sections of each pair, each pair was re-split along a smooth surface through the traced lines (`angles_3d.py --face-points`, see [Correcting the contact face by hand](#correcting-the-contact-face-by-hand)), and the per-cell table was redone on the corrected cells (`segment_3d.py --labels`). All figures and numbers below use the corrected pairs.

![Two-color slices through both pairs next to the segmentation](docs/pairs_preview.png)

Pair 1 (orange and yellow, cells 4 and 3) lies nearer the coverslip and pair 2 (blues, cells 7 and 6) deeper. The non-migratory cells are gray; all three run off the edge of the image. Green spheres are the detected spots, drawn inside see-through cells.

![Both pairs and the non-migratory cells in Blender, with green spots](docs/pairs_render.png)

| Cell | Role | Volume (µm³) | Depth (µm) | Green spots | Spots per 1,000 µm³ |
|---|---|---|---|---|---|
| 4 | pair 1 | 2,917 | 15 | 137 | 47 |
| 3 | pair 1 | 3,511 | 12 | 172 | 49 |
| 7 | pair 2 | 3,496 | 38 | 43 | 12 |
| 6 | pair 2 | 4,006 | 37 | 34 | 8 |
| 2 | non-migratory | 4,687 | 10 | 200 | 43 |
| 5 | non-migratory | 5,912 | 34 | 55 | 9 |
| 1 | non-migratory (edge piece) | 179 | 8 | 10 | 56 |

The deeper cells have about a fifth of the spot density and half the green brightness of the shallow ones, in pairs and non-migratory cells alike, so most of that difference is likely signal lost with depth rather than biology. Compare spot counts only between cells at similar depth, or correct for depth first.

Both pairs, each cut through its contact face, with the outlines over the membrane image:

![Both pairs: Blender views and cross-sections with angles](docs/pairs_angles.png)

| Pair | Plane | Top junction, inside i / j | Bottom junction, inside i / j | Tip i / j | Contact face |
|---|---|---|---|---|---|
| 4 \| 3 | thin | 78° / 136° | 110° / 102° | 95° / 139° | curved: R = 18.7 µm, bows 0.7 µm over 10.4 µm, bulges into 4 |
| 4 \| 3 | wide | 144° / 46° | 41° / 128° | 179° / 93° | flat: bows 0.1 µm over 19.9 µm |
| 7 \| 6 | thin | 85° / 50° | 81° / 40° | 176° / 149° | slightly curved: R = 52 µm, bows 0.6 µm over 14.9 µm, bulges into 6 |
| 7 \| 6 | wide | 119° / 43° | 79° / 72° | 31° / 85° | slightly curved: R = 126 µm, bows 1.1 µm over 33.4 µm, bulges into 7 |

Pair 1's wide plane and pair 2's thin plane run mostly along z, where the optical resolution is about three times coarser and the bright membrane between the cells smears above and below them, so the cell mask bulges there. In pair 2 all four junctions sit on a small ridge of the outline (outside angles of 198° to 239°, where touching cells normally give less than 180°), so treat pair 2's junction angles as the least reliable in the table. In the wide plane, cell 6's far end is where it touches a non-migratory cell, not a free tip, and cell 7's 31° tip is a thin protrusion.

## Setup

```bash
poetry install            # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
poetry run pytest         # 27 tests on synthetic cells and volumes with known answers
pip install bpy           # only for the Blender renders, or run them inside Blender
```

Python 3.12 or newer (`czifile` needs it).

## 1. Segmentation (`segment_3d.py`)

1. **Load**: reads the two fluorescence channels and the voxel size from the CZI metadata. For raw Airyscan files, the *AiryScan Sum* channels are used automatically. Each channel's constant offset is removed (its most common value: 0 for most files, about 10,000 in processed Airyscan files).
2. **Membrane image**: by default both channels are membrane labels, so they are brightness-matched and merged, and cells labeled in either color are found. With `--membrane <color>` only that channel is used.
3. **Segment cells**, in one of two modes:
   - **Dense tissue** (default): outlines the tissue from the membrane network, places one seed per cell at minima of the smoothed membrane signal, and grows cells with a 3D watershed. A competing background seed takes the out-of-focus haze outside the outermost membrane.
   - **Separate cell groups** (`--membrane`): keeps every group of cells above `--min-group` (500 µm³), not only the largest. A membrane label also marks small vesicles inside cells, which would cut cells apart, so bright dots (Hessian blob filter) are replaced by their surroundings first. Seeds and watershed use the membrane signal minus the depth below the group's surface, which puts one seed in the middle of each cell. The faces between touching cells are then smoothed at full resolution by label-wise Gaussian voting (`--face-smooth`, 1 µm), which removes the zig-zag a watershed boundary takes through a noisy image without moving the group's outline.
4. **Classify**: scores each cell by the fraction of its own membrane that is labeled in each channel. The comparison is against the local surroundings, so it holds up with depth. Each cell gets a code: `1` = channel A only, `2` = channel B only, `3` = both, `4` = neither.
5. **Per-channel objects**: also thresholds each channel on its own into 3D connected objects.
6. **Spots** (`--spots <color>`): band-pass (difference of Gaussians, 0.15 and 0.6 µm), threshold at median + 6 × MAD inside cells, connected spots of 4 voxels or more, each assigned to the cell it lies in.

```bash
python segment_3d.py path/to/1.czi -o results
python segment_3d.py path/to/double_pair.czi --membrane magenta --spots green --preview-z 50 160 -o results
# redo classes, spot counts and preview on cells corrected with angles_3d.py --face-points
python segment_3d.py path/to/double_pair.czi --membrane magenta --spots green --labels results/pair_7_6_labels.tif \
    --preview-z 50 160 -o results/corrected
# every time point of a time-lapse, for cell-tracking: <name>_t00_..., <name>_t01_..., and <name>_times.csv
python segment_3d.py path/to/timelapse.czi --time all --seed-h 0.03 --seed-smooth 0.7 --tissue-factor 0.5 -o results
python view_3d.py results/<name>_cell_labels.tif results/<name>_cells.csv   # interactive HTML viewer
```

Channels are picked by their display color in ZEN (`--channels magenta green` by default). Run `segment_3d.py -h` to see every parameter.

| File | Contents |
|---|---|
| `<name>_cells.csv` | One row per cell: volume (µm³), centroid (µm), membrane signal and labeled fraction per channel, class; with `--spots` also spot count and mean intensity of that channel |
| `<name>_cell_labels.tif` | 3D label image, one integer per cell (ImageJ TIFF with µm scale) |
| `<name>_cell_classes.tif` | Cells painted with their class code (1–4) |
| `<name>_<color>_objects.tif/.csv` | Each channel segmented on its own into 3D objects |
| `<name>_<color>_spots.csv` | With `--spots`: one row per spot, with its cell, volume, peak intensity and position (µm) |
| `<name>_overview.tif` | Both raw channels plus labels and classes as one ZCYX stack for Fiji / napari |
| `<name>_preview.png` | Raw vs. segmentation at three z-planes (or `--preview-z`) and one XZ section |
| `<name>_3d.html` | Interactive 3D mesh viewer (from `view_3d.py`) |
| `<name>_times.csv` | With `--time`: each time point's acquisition time (s, from the first) |

### Tuning

| Symptom | Parameter |
|---|---|
| Neighboring cells merged | lower `--seed-h` (default 0.1, or 0.2 with `--membrane`) or `--seed-smooth` (1.0 µm) |
| Single cells split in pieces | raise `--seed-h` or `--seed-smooth`; with `--membrane` also `--depth-scale` (4 µm) |
| Tissue outline too loose / tight | `--tissue-factor` (0.35 × Otsu, or 0.6 with `--membrane`), `--tissue-close` (3 µm, or 1 µm with `--membrane`) |
| Haze at the surface kept as cells | raise `--rim` (3 µm) |
| Too many / too few positive cells | `--positive-fraction A B` (0.3 0.45), `--contrast` (1.3) |
| Too many / too few spots | `--spot-k` (6), `--spot-min-voxels` (4) |

Neighboring cells share a membrane, so a cell next to a labeled cell picks up some signal on that shared face. That is why the positive fraction is set above ~0.3. With `--membrane`, a gap-closing radius above about 1 µm also fills the groove where two cells meet, which flattens the junction angles.

### Runs

| Stack | Mode | Cells | Time | Peak memory |
|---|---|---|---|---|
| Dense tissue, 231 × 512 × 512 | default | 122 | 169 s | 5.3 GB |
| Two cell pairs, 200 × 488 × 488 | `--membrane magenta --spots green` | 7 (+ 651 spots) | 66 s | 2.9 GB |
| Time-lapse, 3 × 157 × 488 × 488 | `--time all --seed-h 0.03 --seed-smooth 0.7 --tissue-factor 0.5` | 85, 78, 80 | 272 s | 3.6 GB |

On a 4-core cloud VM. The dense-tissue time excludes reading the .czi; the two-pair time includes it. The dense-tissue result is identical to the preview above and to the run before the `--membrane` mode was added. The time-lapse needs more seeds than `1.czi` (with the defaults, 44 cells at the first time point, several of them merged neighbors). The dense tissue's cells were not checked against hand-labeled cells. In the two-pair stack, the boundary inside each pair was checked against a hand tracing and corrected (see [Correcting the contact face by hand](#correcting-the-contact-face-by-hand)). Check the preview and the cross-sections, which show the outlines over the raw image.

## 2. Cell meshes (`mesh_3d.py`)

```bash
python mesh_3d.py results/<name>_cell_labels.tif results/<name>_cells.csv -o results/<name>_meshes
```

- Marching cubes on each cell's label at full resolution, with a one-voxel pad so every surface closes.
- Taubin smoothing (300 iterations by default) removes the voxel staircase without shrinking the cell. On the dense tissue, mesh volume matches the voxel count to 0.15 % (median, 1.3 % worst), all 122 meshes are watertight, and meshing takes 43 s. On the two pairs: 0.0 % median, 0.2 % worst, 9 s.
- Coordinates are in µm with axes x, y, z, so meshes import into Blender at true scale and orientation.
- Writes `cell_<id>.stl` per cell, `cells.obj` with every cell as its own named object (`cell_012_green_only`), and `meshes.csv` with sizes and the volume check.

## 3. Blender renders (`blender/render_cells.py`)

```bash
# every cell, colored by class
python blender/render_cells.py results/1_meshes/cells.obj -o results/1_render.png
# chosen cells in their own colors, the others gray and see-through, with the spots as spheres
python blender/render_cells.py results/double_pair_meshes/cells.obj --color 4=#E69F00 --color 3=#F0E442 \
    --color 7=#0072B2 --color 6=#56B4E9 --others "#9a9a9a" --alpha 0.5 \
    --spots results/double_pair_green_spots.csv -o results/double_pair_render.png
# a pair seen face-on to both cutting planes
python blender/render_cells.py results/pair_87_111_cell_*.stl --frame results/pair_87_111_frame.json -o results/pair_87_111.png
# one fixed color per id, e.g. cells painted with their track id by cell-tracking
python blender/render_cells.py results/meshes_t00/cells.obj --color-by-id -o results/tracks_t00.png
```

Headless Cycles render. With `--frame` (written by `angles_3d.py`), it renders the pair face-on to each cutting plane with the pair axis left to right, which gives the 3D views that match the 2D cross-sections. `--blend` also saves the scene for interactive work. It runs with the `bpy` module or inside Blender (`blender -b -P blender/render_cells.py -- <args>`).

## 4. Cell pair angles and contact-face curvature (`angles_3d.py`)

```bash
python angles_3d.py results/1_cell_labels.tif --pair 87 111 --image results/1_overview.tif --channel 1
python angles_3d.py results/double_pair_cell_labels.tif --pair 7 6 --image results/double_pair_overview.tif
python angles_3d.py results/<name>_cell_labels.tif --pair 55+67 62    # 55+67: one cell the segmentation split in two
python angles_3d.py results/double_pair_cell_labels.tif --pair 4 3 --face-points face_4_3.csv   # boundary traced by hand
```

Everything is measured on 2D cell outlines in two cross-sections of the pair's meshes. `--image` draws a channel of the overview stack underneath, resampled in the same plane, so the outlines can be checked against the membranes.

**Cutting planes.** Both planes pass through the center of the contact face and contain its normal, the axis from one cell to the other. A plane that contains this axis crosses the rim of the contact face at a right angle, so the angles there are not skewed by an oblique cut. The two planes differ in the second direction they contain:

- **thin plane**: the pair's thinnest direction across the axis, like a sagittal view of a flat doublet.
- **wide plane**: its widest direction, like a dorsal view.

The face normal and both directions come from principal axes of the label voxels, so placing the planes needs no hand step.

**In each plane (8 angles across both planes: per plane, the top and bottom junctions and both tips):**

| Measurement | Where | How |
|---|---|---|
| Junction angles, top and bottom | where the contact face meets the outer outline | Three branches leave the junction: the contact face and each cell's free outline. Each gets a quadratic fit 0.5–5 µm from the corner, and the angles are the sectors between their tangents at the junction: inside each cell (between the contact face and that cell's free outline, the reported angle) and outside (between the two free outlines, also in the CSV). The three add up to 360°; an outside angle over 180° means the junction sits on a ridge of the outline. |
| Tip angles, one per cell | each cell's outermost point along the pair axis | Angle between the outline's two sides, inside the cell. A rounded end gives about 180°. Also the outline's curvature there, from a circle fitted 5 µm to either side (negative for a dented end), which `forces_3d.py` uses. |
| Contact-face curvature | the cell:cell boundary between the junctions | Geometric circle fit: radius (µm), curvature (1/µm), arc angle (°), and which cell it bulges into. A face bulges away from the cell with the higher pressure. Also the sagitta (how far the face bows off the straight line between its ends) and the fit residual. A face that crosses that line by more than 0.2 µm on both sides is reported as S-shaped. |

The first 0.5 µm next to each corner is left out of the fits, because the voxel grid and smoothing round it off.

**Outputs:** `pair_<i>_<j>_angles.csv` (one row per plane, including inside and outside angles, branch radii, face sagitta and fit residual), `pair_<i>_<j>_sections.png` (both outlines with every tangent, angle and the fitted face drawn on, over the image with `--image`), the two meshes as STL, and `pair_<i>_<j>_frame.json` (origin and axes of the cut) for the Blender views. With `--section-tifs`, also each plane's two outlines as a 2D label image (`pair_<i>_<j>_thin_section.tif`, `_wide_section.tif`) for the Fiji macro below.

### Correcting the contact face by hand

When the segmentation puts the cell:cell boundary in the wrong place, `--face-points` takes points on the true boundary (a CSV with `x_um, y_um, z_um`), for example traced on the two cross-sections: a point (u, v) in a section plot is `origin + u·axis + v·thin` (or `wide`) from `_frame.json`. Points closer than 1 µm to the pair's outer surface are dropped, since a traced line often runs on along the outline. A smooth surface (quadratic in both directions across the pair axis, with a small penalty on the curvature terms the points do not pin down) is fitted through the rest, and both cells are re-split along it; bits cut off from the main body of a cell go to its partner. The pair is then measured as usual, with new cutting planes through the new contact face. `pair_<i>_<j>_labels.tif` holds the whole label volume with the pair corrected, so the next pair can be run on it, and `mesh_3d.py` and `segment_3d.py --labels` redo the meshes and per-cell counts.

```bash
python angles_3d.py results/double_pair_cell_labels.tif --pair 4 3 --face-points face_4_3.csv \
    --image results/double_pair_overview.tif -o results
python angles_3d.py results/pair_4_3_labels.tif --pair 7 6 --face-points face_7_6.csv \
    --image results/double_pair_overview.tif -o results    # results/pair_7_6_labels.tif: both pairs corrected
```

On the two-pair stack the boundary was traced by hand on both cross-sections of each pair, as cut through the automatic split. Median distance, in those cross-sections, from the traced line to the boundary:

| Pair | Plane | Automatic split | Corrected |
|---|---|---|---|
| 4 \| 3 | thin | 2.6 µm | 0.6 µm |
| 4 \| 3 | wide | 5.1 µm | 1.2 µm |
| 7 \| 6 | thin | 1.0 µm | 0.6 µm |
| 7 \| 6 | wide | 1.3 µm | 0.6 µm |

The fitted surfaces pass within 1.1 µm (pair 1) and 0.7 µm (pair 2) RMS of the traced points. The correction moved 707 µm³ and 425 µm³ between the two cells and turned the contact face by 42° (pair 1) and 14° (pair 2). Letting the corrected boundary snap to the brightest membrane within 1.5 µm made the faces S-shaped, so the fitted surface is used as is.

### Accuracy on synthetic pairs

`benchmarks/angle_accuracy.py` voxelizes pairs with known geometry at the dense-tissue stack's voxel size (0.29 × 0.21 × 0.21 µm), meshes them and measures them with the defaults. Raw results are in `benchmarks/results/angle_accuracy.csv`.

| Quantity | Test shapes | n | Mean abs. error | Max abs. error | Bias |
|---|---|---|---|---|---|
| Junction angle, outside | two spheres pressed together, flat face, outside angle 58–151° (5 cases) | 20 | 2.7° | 10.5° | −2.3° |
| Junction angle, inside each cell | same | 40 | 1.7° | 5.6° | +1.1° |
| Tip angle | wedge-shaped ends, 90°, 120°, 140° | 6 | 1.0° | 1.7° | −0.5° |
| Contact-face radius | spherical face, R = 12 µm | 2 | 0.06 µm | 0.09 µm | |

How the defaults were chosen, on the same shapes and on the real pairs:

- **Smoothing.** With 100 Taubin iterations, the z-staircase left on the meshes biased angles in planes containing z (mean error 3.2°, worst 12°). 300 iterations brought that to 2.6° and 10.5° without changing volumes.
- **Tangent model.** A circle fit overfit short, nearly straight sides (tip errors up to 98°). A quadratic fit kept all tip errors under 2°.
- **Face circle.** An algebraic (Kasa) circle fit alone read nearly flat real faces as tightly curved (R = 12 µm for cells 87 + 111's thin-plane face, which bows only 0.4 µm over 8.8 µm). The geometric fit reads it as nearly flat (R ≈ 63 µm) and gives the same result as before on the synthetic face.

**Limits.** Errors are largest for small cells (6 µm radius) and in planes that contain the z axis, where voxels are coarsest and the optical resolution is coarser still. Smoothing rounds sharp notches a little, so outside angles read about 2° low on average. Real outlines are rougher than these shapes, and the result depends on the segmentation, so check `_sections.png` before using a number.

### The same measurements in Fiji (`fiji/pair_angles.ijm`)

For checking a section by eye, or measuring one cut in Fiji, `fiji/pair_angles.ijm` runs the 2D measurements in ImageJ's macro language. Its input is a calibrated 2D label image of one cross-section (cell i = 1, cell j = 2, pair axis left to right), such as the `--section-tifs` output or a slice made with Image > Stacks > Reslice.

```bash
python angles_3d.py results/1_cell_labels.tif --pair 87 111 --section-tifs
xvfb-run -a java -jar ij.jar -batch fiji/pair_angles.ijm \
    "input=results/pair_87_111_thin_section.tif output=results/thin_fiji.csv overlay=results/thin_fiji.png plane=thin"
```

Run from Fiji's menu instead, it asks for the settings, adds a row to a "Pair angles" table and draws the tangents and the face circle over the image. It traces each cell along its pixel edges, fits the same quadratics 0.5–5 µm from each corner, and uses Edit > Selection > Fit Circle for the face and the tips. Spline-smoothing the traced outlines first rounded off the junctions and moved the angles by up to 5°, so the outlines are not smoothed. Tested with ImageJ 1.54p (from Maven Central) under a virtual display; the paths must not contain spaces.

`benchmarks/fiji_vs_python.py` runs both on the same sections (raw numbers in `benchmarks/results/fiji_vs_python.csv`):

| Sections | Junction angles | Tip angles | Contact-face radius |
|---|---|---|---|
| 3 synthetic doublets | Fiji 2.0° from the exact values on average, Python 1.7° | Fiji and Python within 1.8° on average | both read the flat faces as flat |
| 3 example pairs | Fiji and Python within 2.9° on average inside the cells (worst 14°, 87 + 111's top junction in the wide plane), 4.8° outside | within 7.8° on average (worst 26°, cell 3 in the thin plane) | within 1.3 µm on the clearly curved faces (18.7 vs 18.8 µm, 52.4 vs 51.2, 126.3 vs 126.1); 63 vs 85 µm and 83 vs 64 µm on 87 + 111's nearly flat faces |

The largest gaps are at corners where the outline is least well defined, so a big difference between the two is a reason to check that number by eye.

## 5. Tensions and pressures (`forces_3d.py`)

```bash
python forces_3d.py results/pair_87_111_angles.csv
python forces_3d.py results/pair_7_6_angles.csv --planes wide    # leave out a poor plane
```

An image shows shape, not force. But touching cells at rest take the shape that balances the forces on their surfaces, as soap bubbles do, so the angles and curvatures from `angles_3d.py` can be inverted for forces. The pair is modeled as three surfaces under tension: the contact face (γ_face) and each cell's free outer surface (γ_i, γ_j). Results are relative: tensions in units of the mean free-surface tension γ̄, pressures in γ̄ per µm. Absolute values would need one force calibration.

| Step | Model | How |
|---|---|---|
| Tensions | Young–Dupré force balance at each junction | The three tensions, each pulling along its surface's tangent, add up to zero: two linear equations per junction. The four junctions (top and bottom, in both planes) are stacked into one system A γ = 0 and solved by least squares (SVD: the singular vector with the smallest singular value). One junction alone gives the sine rule γ_face : γ_i : γ_j = sin θ_outside : sin θ_j : sin θ_i, and a symmetric pair gives γ_face = 2γ cos(θ_outside / 2). |
| Pressures | Young–Laplace, Δp = 2γH | H is the surface's mean curvature: the average of its curvatures in the thin and wide planes, which are perpendicular and both contain the surface normal (Euler's theorem). Across the contact face this gives p_i − p_j; at each cell's tip, its pressure over the outside. |
| Checks | | The leftover force per junction (how well one set of tensions fits all four junctions); junctions where the outside angle is over 180°, which no positive tensions can balance; and p_i − p_j from the face against the difference of the two tip pressures. |
| Error bars | Monte Carlo | Angles redrawn with 3° noise (the angle error on synthetic pairs, below) and curvatures with 10 %; 16th–84th percentiles. They cover measurement noise only. A large leftover force means the model itself does not fit. |

**Outputs:** `pair_<i>_<j>_forces.csv` (combined tensions, pressures, error bars and checks) and `pair_<i>_<j>_junction_forces.csv` (the tensions each junction gives on its own). The angle CSV needs the tip curvature columns that `angles_3d.py` now writes.

**Accuracy on synthetic pairs.** `benchmarks/force_accuracy.py` builds 8 pairs in exact equilibrium from chosen tensions and radii (`synthetic.tension_doublet`: three spherical surfaces meeting at one rim), voxelizes them at the dense-tissue stack's voxel size, and meshes and measures them with the defaults. Raw results are in `benchmarks/results/force_accuracy.csv`.

| Quantity | True values | Mean abs. error | Max abs. error |
|---|---|---|---|
| Tensions (face and each free surface) | 0.6–1.6 γ̄ | 0.018 | 0.063 |
| p_i − p_j across the face | 0.013–0.133 γ̄/µm | 0.007 | 0.020 |
| p_i − p_j from the tips | same | 0.010 | 0.030 |
| Tip pressure over the outside | 0.20–0.33 γ̄/µm | 0.006 | 0.018 |

The leftover force was at most 0.06 per junction on these pairs; above 0.1, the summary says the model does not fit.

**On the example pairs:**

| Pair | Junctions that balance | Contact-face tension, combined | Leftover force | Reading |
|---|---|---|---|---|
| 87 + 111 (dense tissue) | 4 of 4 | 1.38 | 0.73 | One set of tensions does not fit: single junctions give 0.30 to 1.98. In tissue each "free" surface is really a contact with a different neighbor at each junction, so only the per-junction rows mean something. |
| 4 + 3 | 3 of 4 | 0.28 | 0.33 | Single junctions give 0.28 to 0.67. p_4 − p_3 is −0.015 across the nearly flat face but −0.41 from the tips, so the pressures do not check out. |
| 7 + 6 | 0 of 4 | – | – | Every outside angle is 198° to 239°. Either something pulls on the free surfaces near the contact (these pairs are attached to other cells), or the angles are off. Its thin plane runs along z, where they are least reliable. |

**Limits.** The model assumes one uniform tension per surface, a pair at rest, and free surfaces that touch only the surrounding medium. All three example pairs touch other cells, and their outlines are rougher than the synthetic ones, so on this data the output mostly shows how far each pair is from a free-standing pair.

## Tests

```bash
poetry run pytest
```

Tests cover offset removal and spot detection, junction angles on three doublets, sectors at a ridge-shaped junction, tip angles on wedges, the curvature radius and bulge direction of a curved face, the pair axis and plane directions, re-splitting a pair along traced points, tensions and pressures recovered from synthetic pairs in equilibrium (plus the sine rule, Young–Dupré, and junctions that cannot balance), mesh closure, orientation and volume, mesh axis order, and merging split cells. The Fiji macro test runs only when `IMAGEJ` names the command that runs ImageJ, e.g. `IMAGEJ="xvfb-run -a java -jar ij.jar" poetry run pytest tests/test_fiji.py`.
