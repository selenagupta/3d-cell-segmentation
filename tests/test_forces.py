"""Tension and pressure inference on angles and on synthetic pairs with known tensions."""

import numpy as np
import pandas as pd
import pytest

import angles_3d as A
import forces_3d as F
from mesh_3d import cell_meshes
from synthetic import doublet_angles, tension_doublet

SPACING = (0.29, 0.21, 0.21)


@pytest.mark.parametrize("radius, distance", [(8, 4), (8, 8), (8, 12)])
def test_symmetric_pair_follows_young_dupre(radius, distance):
    # Equal spheres pressed together: γ_face = 2 γ cos(θ_outside / 2) = γ d / R.
    inside, _ = doublet_angles(radius, distance)
    g, leftover = F.solve_tensions([(inside, inside)] * 4)
    assert np.allclose(g, [distance / radius, 1, 1], atol=1e-9)
    assert leftover < 1e-9


def test_one_junction_gives_the_sine_rule():
    ti, tj = 100.0, 130.0
    out = 360 - ti - tj
    g, _ = F.solve_tensions([(ti, tj)])
    s = np.sin(np.radians([out, tj, ti]))
    assert np.allclose(g / g[0], s / s[0])


def test_outside_angle_over_180_cannot_balance():
    g, leftover = F.solve_tensions([(80, 80)])
    assert np.isnan(g).all() and np.isnan(leftover)


@pytest.mark.parametrize("case", [
    dict(r1=7, r2=9, gamma_face=0.8),
    dict(r1=6, r2=10, gamma_face=1.0),
    dict(r1=8, r2=8, gamma_face=1.0, gamma_1=1.2, gamma_2=0.8),
])
def test_recovers_known_tensions_and_pressures(case):
    labels, truth = tension_doublet(**case, spacing=SPACING)
    meshes = dict(cell_meshes(labels, SPACING))
    _, results = A.measure_pair(labels, SPACING, meshes[1], meshes[2], 1, 2)
    junctions, summary = F.summarize(A.table(1, 2, results), n=200)
    s = summary.iloc[0]
    gbar = (truth["gamma_1"] + truth["gamma_2"]) / 2
    est = s[["tension_face", "tension_i", "tension_j"]].to_numpy(float)
    true = np.array([truth["gamma_face"], truth["gamma_1"], truth["gamma_2"]]) / gbar
    assert np.abs(est - true).max() < 0.05
    assert s["leftover_force"] < F.LEFTOVER_OK
    assert s["unbalanced_junctions"] == 0
    # Pressures in units of the mean free-surface tension per µm.
    assert s["dp_ij_face"] == pytest.approx(truth["dp_12"] / gbar, rel=0.1)
    assert s["dp_ij_tips"] == pytest.approx(truth["dp_12"] / gbar, rel=0.1)
    assert s["p_i_outside"] == pytest.approx(truth["p1"] / gbar, rel=0.05)
    assert s["p_j_outside"] == pytest.approx(truth["p2"] / gbar, rel=0.05)
    # The error bars bracket the estimate.
    assert s["tension_face_lo"] <= s["tension_face"] <= s["tension_face_hi"]


def test_reports_unbalanced_junctions():
    row = dict(cell_i=7, cell_j=6, plane="thin", face_bulge="flat", face_curvature_per_um=0.0,
               tip_i_curvature_per_um=0.1, tip_j_curvature_per_um=0.1)
    df = pd.DataFrame([row | dict(top_angle_in_i=85, top_angle_in_j=50, top_angle_outside=225,
                                  bottom_angle_in_i=81, bottom_angle_in_j=40, bottom_angle_outside=239)])
    junctions, summary = F.summarize(df, n=50)
    assert summary.loc[0, "unbalanced_junctions"] == 2
    assert np.isnan(summary.loc[0, "tension_face"])
    assert "outside angle over 180°" in F.report(junctions, summary)
