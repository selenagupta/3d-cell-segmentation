"""Angle and curvature measurements on synthetic cell pairs with known geometry."""

import numpy as np
import pytest

import angles_3d as A
from mesh_3d import cell_meshes
from synthetic import doublet, doublet_angles

SPACING = (0.29, 0.21, 0.21)  # the Airyscan stacks' voxel size, µm (z, y, x)


def measure(labels):
    meshes = dict(cell_meshes(labels, SPACING))
    frame, results = A.measure_pair(labels, SPACING, meshes[1], meshes[2], 1, 2)
    return frame, A.table(1, 2, results).set_index("plane")


@pytest.mark.parametrize("radius, distance", [(8, 8), (8, 11.2), (8, 4)])
def test_doublet_junction_angles(radius, distance):
    inside, outside = doublet_angles(radius, distance)
    _, t = measure(doublet(radius, distance, SPACING)[0])
    out = t[["top_angle_outside", "bottom_angle_outside"]].to_numpy()
    ins = t[["top_angle_in_i", "top_angle_in_j", "bottom_angle_in_i", "bottom_angle_in_j"]].to_numpy()
    # Worst case is the shallow notch (d = R/2, 151° outside): about 3° mean error.
    assert np.abs(out - outside).mean() < 4
    assert np.abs(out - outside).max() < 8
    assert np.abs(ins - inside).mean() < 3
    # The three angles at a junction add up to 360°.
    for side in ("top", "bottom"):
        total = t[[f"{side}_angle_in_i", f"{side}_angle_in_j", f"{side}_angle_outside"]].sum(axis=1)
        assert np.allclose(total, 360, atol=0.03)  # table values are rounded to 0.01°


def test_junction_sectors_add_up_and_allow_a_ridge():
    def unit(deg):
        return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    # Ordinary junction: face down, free outlines left and right and a bit up.
    assert np.allclose(A.junction_sectors(unit(-90), unit(170), unit(10)), (100, 100, 160))
    # Junction on a ridge: both free outlines slope down, so outside is over 180°.
    a_i, a_j, out = A.junction_sectors(unit(-95), unit(-165), unit(-40))
    assert np.allclose((a_i, a_j, out), (70, 55, 235))


def test_axis_points_from_cell_i_to_cell_j():
    frame, _ = measure(doublet(8, 8, SPACING)[0])
    assert frame["axis"] @ np.array([1.0, 0, 0]) > 0.99
    assert abs(frame["thin"] @ frame["wide"]) < 1e-6
    assert abs(frame["thin"] @ frame["axis"]) < 0.05


def test_flat_contact_face_has_negligible_arc():
    _, t = measure(doublet(8, 8, SPACING)[0])
    assert (t.face_arc_deg < 3).all()
    assert (t.face_bulge == "flat").all()


def test_curved_contact_face_radius_and_bulge():
    # Two spheres; the cell boundary is a sphere of radius 12 µm centered on
    # cell 1's side, so the face bulges into cell 2 (higher pressure in cell 1).
    radius, distance, face_radius = 8.0, 8.0, 12.0
    half = (radius + 2, radius + 2, radius + distance / 2 + 2)
    z, y, x = np.meshgrid(*[np.arange(-h, h, s) for h, s in zip(half, SPACING)], indexing="ij")
    union = ((x + distance / 2) ** 2 + y ** 2 + z ** 2 <= radius ** 2) | \
            ((x - distance / 2) ** 2 + y ** 2 + z ** 2 <= radius ** 2)
    inside = (x + face_radius) ** 2 + y ** 2 + z ** 2 <= face_radius ** 2
    labels = np.zeros(x.shape, np.uint16)
    labels[union & inside] = 1
    labels[union & ~inside] = 2
    _, t = measure(labels)
    assert np.allclose(t.face_radius_um, face_radius, rtol=0.03)
    assert (t.face_bulge == "into j").all()


@pytest.mark.parametrize("tip_angle", [90, 120])
def test_tip_angle_of_wedge_shaped_cells(tip_angle):
    # A disc-like pair whose far ends are wedges with a known opening angle in the x-y plane.
    radius, half_length = 8.0, 9.0
    half = (radius + 2, radius + 2, half_length + 2)
    z, y, x = np.meshgrid(*[np.arange(-h, h, s) for h, s in zip(half, SPACING)], indexing="ij")
    slope = 1 / np.tan(np.radians(tip_angle / 2))
    body = (y ** 2 + z ** 2 <= radius ** 2) & (np.abs(x) <= half_length - slope * np.abs(y))
    labels = np.zeros(x.shape, np.uint16)
    labels[body & (x < 0)] = 1
    labels[body & (x >= 0)] = 2
    frame, t = measure(labels)
    # The plane containing y shows the wedge; which of thin/wide that is depends on the shape.
    plane = "thin" if abs(frame["thin"][1]) > 0.9 else "wide"
    tips = t.loc[plane, ["tip_i_angle", "tip_j_angle"]].to_numpy(float)
    assert np.abs(tips - tip_angle).max() < 5


def test_cells_that_do_not_touch_raise():
    labels = np.zeros((40, 40, 40), np.uint16)
    labels[5:15, 5:15, 5:15] = 1
    labels[25:35, 25:35, 25:35] = 2
    with pytest.raises(ValueError):
        A.pair_frame(labels, SPACING, 1, 2)


def test_pair_volume_merges_split_cells():
    labels = np.array([[[1, 2, 3, 4]]])
    assert A.pair_volume(labels, [1, 2], [3]).tolist() == [[[1, 1, 2, 0]]]
    assert A.parse_group("55+67") == [55, 67]


def test_split_along_traced_points_moves_a_wrong_boundary():
    # An ellipsoid pair whose true boundary is tilted 31° but was split straight down the middle.
    z, y, x = np.indices((44, 64, 110)) * np.reshape(SPACING, (3, 1, 1, 1))
    cz, cy, cx = 6.3, 6.6, 11.4
    union = ((x - cx) / 10) ** 2 + ((y - cy) / 6) ** 2 + ((z - cz) / 5) ** 2 < 1
    true_i = x < cx + 0.6 * (y - cy)
    wrong = np.where(union, np.where(x < cx + 2, 1, 2), 0).astype(np.uint8)
    # Points on the true boundary, traced on two perpendicular planes through the middle.
    s = np.linspace(-4, 4, 41)
    pts = np.vstack([np.column_stack([cx + 0.6 * s, cy + s, np.full_like(s, cz)]),
                     np.column_stack([np.full_like(s, cx), np.full_like(s, cy), cz + s])])
    fixed, rms = A.split_along_points(wrong, SPACING, pts)
    assert rms < 0.05
    assert np.array_equal(fixed > 0, union)
    wrong_before = (wrong[union] == 1) != true_i[union]
    wrong_after = (fixed[union] == 1) != true_i[union]
    assert wrong_before.mean() > 0.1
    assert wrong_after.mean() < 0.005
