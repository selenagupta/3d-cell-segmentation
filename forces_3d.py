"""Relative surface tensions and pressures of a cell pair, from its angles and curvatures.

Reads `pair_<i>_<j>_angles.csv` from angles_3d.py and models the pair as three
surfaces under tension that pull on each other where they meet, like a double
soap bubble: the contact face between the cells (tension γ_face) and the free
outer surface of each cell (γ_i, γ_j). An image gives shape, not force, so
everything comes out relative: tensions in units of the mean free-surface
tension γ̄ = (γ_i + γ_j) / 2, pressures in γ̄ per µm.

- **Tensions** (Young–Dupré force balance). At each junction the three
  tensions, each pulling along its own surface's tangent, add up to zero.
  With the face tangent along x, cell i's free outline at angle θ_i (the angle
  inside cell i) and cell j's at -θ_j, that is two linear equations
  (x and y) in the three tensions. Each junction alone fixes their ratios
  (the sine rule: γ_face : γ_i : γ_j = sin θ_outside : sin θ_j : sin θ_i).
  All four junctions (top and bottom, thin and wide planes) together give
  eight equations, A γ = 0, solved by least squares: γ is the right singular
  vector of A with the smallest singular value. The leftover force, |A γ| per
  junction, says how well one set of tensions explains every junction.
  For a symmetric pair this reduces to the Young–Dupré relation
  γ_face = 2 γ cos(θ_outside / 2).
- **Pressures** (Young–Laplace). Across a surface under tension γ, the
  pressure jumps by 2 γ H, with H its mean curvature. The thin and wide planes
  are perpendicular and both contain the surface normal at the middle of the
  contact face and at each cell's far end (tip), so the mean of the two
  section curvatures there is the mean curvature (Euler's theorem). That gives
  p_i - p_j across the face, and p_i - p_outside, p_j - p_outside at the tips.
- **Checks.** The two routes to p_i - p_j (across the face, or the difference
  of the two tip pressures) should agree; their gap is reported. A junction
  where no positive tensions balance (e.g. one angle over 180°) is flagged.
- **Error bars.** Angles are redrawn with Gaussian noise of --angle-error
  degrees (default 3°, the mean error on the synthetic pairs in the README)
  and curvatures with --curvature-error (relative, default 10 %); the 16th
  and 84th percentiles of the results are reported.

    python forces_3d.py results/pair_87_111_angles.csv
    python forces_3d.py results/pair_7_6_angles.csv --planes wide   # leave out a poor plane

Writes `pair_<i>_<j>_forces.csv` (one row: combined tensions, pressures, error
bars and checks) and `pair_<i>_<j>_junction_forces.csv` (the tensions each
junction gives on its own).

The model assumes each surface has one uniform tension, the pair is at rest,
and the free surfaces touch only the medium. Cells packed in tissue are also
pushed by their neighbors, so their free-surface curvature (and the tip
pressures) mean less there than for an isolated pair.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

POSITIONS = ("top", "bottom")
LEFTOVER_OK = 0.1  # leftover force per junction on the synthetic pairs: 0.02-0.05


def junction_rows(theta_i, theta_j):
    """The two force-balance equations of one junction, in (γ_face, γ_i, γ_j)."""
    a, b = np.radians(theta_i), np.radians(theta_j)
    return np.array([[1.0, np.cos(a), np.cos(b)],
                     [0.0, np.sin(a), -np.sin(b)]])


def solve_tensions(angles):
    """Tensions that best balance every junction.

    `angles` is a list of (θ_i, θ_j) in degrees, the angles inside each cell.
    Returns (γ as an array (face, i, j) scaled so (γ_i + γ_j) / 2 = 1, RMS
    leftover force per junction in the same units). γ is NaN if the best
    balance needs a negative tension.
    """
    a = np.vstack([junction_rows(ti, tj) for ti, tj in angles])
    g = np.linalg.svd(a)[2][-1]
    g = g * np.sign(g.sum())
    if (g <= 0).any():
        return np.full(3, np.nan), np.nan
    g = g / ((g[1] + g[2]) / 2)
    leftover = (a @ g).reshape(-1, 2)
    return g, float(np.sqrt((leftover ** 2).sum(1).mean()))


def face_curvature(row):
    """Signed contact-face curvature in one plane: > 0 bulging into cell j (p_i > p_j)."""
    bulge = row["face_bulge"]
    if bulge == "S-shaped":
        return np.nan
    if bulge == "flat":
        return 0.0
    return row["face_curvature_per_um"] * (1 if bulge == "into j" else -1)


def pressures(g, face_k, tip_i_k, tip_j_k):
    """Pressure differences from the tensions and mean curvatures (each a pair of section curvatures)."""
    dp_face = 2 * g[0] * np.mean(face_k)
    p_i = 2 * g[1] * np.mean(tip_i_k)
    p_j = 2 * g[2] * np.mean(tip_j_k)
    return dict(dp_ij_face=dp_face, p_i_outside=p_i, p_j_outside=p_j, dp_ij_tips=p_i - p_j)


def measure(df):
    """Point estimates: per-junction and combined tensions, and the pressures."""
    rows, angles = [], []
    for _, r in df.iterrows():
        for pos in POSITIONS:
            ti, tj, to = (r[f"{pos}_angle_in_i"], r[f"{pos}_angle_in_j"], r[f"{pos}_angle_outside"])
            g, _ = solve_tensions([(ti, tj)])
            rows.append(dict(plane=r["plane"], junction=pos, angle_in_i=ti, angle_in_j=tj,
                             angle_outside=to, tension_face=g[0], tension_i=g[1], tension_j=g[2],
                             balanced=bool(np.isfinite(g).all())))
            angles.append((ti, tj))
    g, leftover = solve_tensions(angles)
    face_k = [face_curvature(r) for _, r in df.iterrows()]
    p = pressures(g, face_k, df["tip_i_curvature_per_um"], df["tip_j_curvature_per_um"])
    return rows, angles, g, leftover, face_k, p


def noisy(df, angles, face_k, angle_error, curvature_error, n, seed=0):
    """Monte Carlo spread of the combined tensions and the pressures."""
    rng = np.random.default_rng(seed)
    ang = np.asarray(angles, float)
    fk = np.asarray(face_k, float)
    tk_i = df["tip_i_curvature_per_um"].to_numpy(float)
    tk_j = df["tip_j_curvature_per_um"].to_numpy(float)
    draws = []
    for _ in range(n):
        a = ang + rng.normal(0, angle_error, ang.shape)
        g, _ = solve_tensions(a)
        scale = lambda k: k * (1 + rng.normal(0, curvature_error, k.shape))  # noqa: E731
        p = pressures(g, scale(fk), scale(tk_i), scale(tk_j))
        draws.append([*g, *p.values()])
    return np.array(draws)


def summarize(df, angle_error=3.0, curvature_error=0.1, n=2000):
    """(per-junction table, one-row summary table) for the rows of an angles table."""
    rows, angles, g, leftover, face_k, pr = measure(df)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns when nothing balances
        lo, hi = np.nanpercentile(noisy(df, angles, face_k, angle_error, curvature_error, n), [16, 84], axis=0)
    summary = dict(cell_i=df.loc[0, "cell_i"], cell_j=df.loc[0, "cell_j"], planes="+".join(df["plane"]),
                   junctions=len(rows), unbalanced_junctions=sum(not r["balanced"] for r in rows),
                   leftover_force=leftover)
    values = dict(zip(("tension_face", "tension_i", "tension_j"), g)) | pr
    for k, (name, v) in enumerate(values.items()):
        summary.update({name: v, f"{name}_lo": lo[k], f"{name}_hi": hi[k]})
    return pd.DataFrame(rows).round(4), pd.DataFrame([summary]).round(4)


def report(junctions, summary):
    """Plain-language lines for the terminal."""
    s = summary.iloc[0]
    i, j = s["cell_i"], s["cell_j"]
    lines = [junctions[["plane", "junction", "angle_in_i", "angle_in_j", "angle_outside", "tension_face",
                        "tension_i", "tension_j"]].to_string(index=False, na_rep="-")]
    if s["unbalanced_junctions"]:
        lines.append(f"{s['unbalanced_junctions']} of {s['junctions']} junctions have an outside angle over 180°: "
                     "no positive tensions balance them, so something the model leaves out (e.g. a "
                     "neighboring cell) pulls on the free surfaces there.")
    if not np.isfinite(s["tension_face"]):
        lines.append("No single set of positive tensions fits these junctions.")
        return "\n".join(lines)

    def rng(name):
        return f"{s[name]:.2f} ({s[name + '_lo']:.2f}–{s[name + '_hi']:.2f})"

    lines.append(f"combined, in units of the mean free-surface tension: contact face {rng('tension_face')}, "
                 f"cell {i} {rng('tension_i')}, cell {j} {rng('tension_j')}")
    fit = "fits" if s["leftover_force"] <= LEFTOVER_OK else "does NOT fit"
    lines.append(f"leftover force {s['leftover_force']:.2f} per junction (≤{LEFTOVER_OK} on the synthetic "
                 f"pairs): one set of tensions {fit} every junction")
    lines.append(f"pressure p_{i} - p_{j}: {s['dp_ij_face']:+.3f} across the face, {s['dp_ij_tips']:+.3f} from "
                 f"the tips (should agree); p_{i} - p_out {s['p_i_outside']:+.3f}, "
                 f"p_{j} - p_out {s['p_j_outside']:+.3f}, in mean free-surface tension per µm")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("angles", type=Path, help="pair_<i>_<j>_angles.csv from angles_3d.py")
    ap.add_argument("--planes", nargs="+", default=["thin", "wide"], choices=["thin", "wide"],
                    help="planes to use (default: both)")
    ap.add_argument("--angle-error", type=float, default=3.0, help="angle error for the error bars, degrees")
    ap.add_argument("--curvature-error", type=float, default=0.1,
                    help="relative curvature error for the error bars")
    ap.add_argument("--draws", type=int, default=2000, help="Monte Carlo draws for the error bars")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: next to the angles)")
    p = ap.parse_args()

    df = pd.read_csv(p.angles)
    df = df[df["plane"].isin(p.planes)].reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"no rows for planes {p.planes} in {p.angles.name}")
    if "tip_i_curvature_per_um" not in df:
        raise SystemExit(f"{p.angles.name} has no tip curvatures: rerun angles_3d.py")
    junctions, summary = summarize(df, p.angle_error, p.curvature_error, p.draws)

    out = p.out or p.angles.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = p.angles.name.removesuffix("_angles.csv")
    junctions.to_csv(out / f"{stem}_junction_forces.csv", index=False)
    summary.to_csv(out / f"{stem}_forces.csv", index=False)
    print(report(junctions, summary))
    print(f"-> {out / stem}_forces.csv, _junction_forces.csv")


if __name__ == "__main__":
    main()
