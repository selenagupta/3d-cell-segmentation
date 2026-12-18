// Contact angles and contact-face curvature of a cell pair, on one 2D cross-section.
//
// Fiji / ImageJ macro version of the 2D measurements in angles_3d.py, for
// checking a section by eye or measuring one that was cut in Fiji. Input: a
// calibrated 2D label image of one cross-section, cell i = 1 and cell j = 2
// (values can be changed), with the pair axis roughly left to right (cell i on
// the left), e.g. `pair_<i>_<j>_thin_section.tif` from
// `angles_3d.py --section-tifs`, or a slice of a label stack made with
// Image > Stacks > Reslice.
//
// For each cell the largest region is traced along its pixel edges and
// resampled every 0.1 um (Edit > Selection > Interpolate, without spline
// smoothing, which rounds off the junctions). The contact face is the longest run of cell i's outline that
// lies on cell j's. At each end of the face (a junction) the three branches -
// the face and each cell's free outline - get a quadratic fit 0.5-5 um from the
// corner, and the angles between their tangents are reported inside each cell
// and outside. At each cell's far end (tip), the angle between the outline's
// sides and the radius of a circle fitted 5 um to either side. A circle
// (Edit > Selection > Fit Circle) is fitted to the face away from the
// junctions: radius, curvature, arc angle, sagitta and which cell it bulges
// into.
//
// Interactive: open the label image and run the macro; a dialog asks for the
// settings, each run adds a row to the "Pair angles" table and the fits are
// drawn as an overlay. Batch:
//
//   xvfb-run -a java -jar ij.jar -batch fiji/pair_angles.ijm \
//       "input=pair_87_111_thin_section.tif output=thin_fiji.csv plane=thin"
//
// (tested with ImageJ 1.54p; it needs a display, real or virtual, and paths
// without spaces). Keys: input, output (CSV), overlay (PNG of the fits),
// plane, i, j, skip, reach, step, tol.

var CELL_I = 1;
var CELL_J = 2;
var SKIP = 0.5;   // um of outline ignored next to each corner
var REACH = 5.0;  // um of outline fitted at each corner
var DS = 0.1;     // outline sampling step, um
var TOL = 0.1;    // um: outline points this close to the other cell's outline are on the contact face
var PX = 1;       // pixel size, um
var PLANE = "";

main();

function main() {
    args = getArgument();
    input = ""; output = ""; overlayPath = "";
    if (args == "") {
        Dialog.create("Pair angles");
        Dialog.addNumber("Label of cell i (left)", CELL_I);
        Dialog.addNumber("Label of cell j (right)", CELL_J);
        Dialog.addNumber("Skip next to corners (um)", SKIP);
        Dialog.addNumber("Fit length at corners (um)", REACH);
        Dialog.addString("Plane name", getTitle());
        Dialog.show();
        CELL_I = Dialog.getNumber(); CELL_J = Dialog.getNumber();
        SKIP = Dialog.getNumber(); REACH = Dialog.getNumber();
        PLANE = Dialog.getString();
    } else {
        parts = split(args, " ");
        for (k = 0; k < parts.length; k++) {
            kv = split(parts[k], "=");
            if (kv.length != 2) exit("bad argument: " + parts[k]);
            key = kv[0]; value = kv[1];
            if (key == "input") input = value;
            else if (key == "output") output = value;
            else if (key == "overlay") overlayPath = value;
            else if (key == "plane") PLANE = value;
            else if (key == "i") CELL_I = parseInt(value);
            else if (key == "j") CELL_J = parseInt(value);
            else if (key == "skip") SKIP = parseFloat(value);
            else if (key == "reach") REACH = parseFloat(value);
            else if (key == "step") DS = parseFloat(value);
            else if (key == "tol") TOL = parseFloat(value);
            else exit("unknown argument: " + key);
        }
        setBatchMode(true);
        if (input != "") open(input);
        if (PLANE == "") PLANE = getTitle();
    }
    getPixelSize(unit, pw, ph);
    if (pw != ph) exit("pixels must be square");
    PX = pw;
    if (unit == "pixel" || unit == "pixels") print("warning: image is not calibrated; lengths are in pixels");

    li = outlineOf(CELL_I);
    lj = outlineOf(CELL_J);
    ni = li.length / 2; nj = lj.length / 2;
    xi = Array.slice(li, 0, ni); yi = Array.slice(li, ni);
    xj = Array.slice(lj, 0, nj); yj = Array.slice(lj, nj);

    // Contact face: the longest run of outline i within TOL of outline j.
    sharedI = sharedWith(xi, yi, xj, yj);
    sharedJ = sharedWith(xj, yj, xi, yi);
    best = 0; start = -1;
    for (k = 0; k < ni; k++) {
        if (sharedI[k] && !sharedI[(k - 1 + ni) % ni]) {
            len = 0;
            while (sharedI[(k + len) % ni] && len < ni) len++;
            if (len > best) { best = len; start = k; }
        }
    }
    if (start < 0) exit("the two cells do not share a contact face in this section");
    endA = start; endB = (start + best - 1) % ni;

    // Junctions: angles inside i, inside j, outside; and the tangent directions for the overlay.
    ja = junction(xi, yi, xj, yj, sharedJ, endA, -1);
    jb = junction(xi, yi, xj, yj, sharedJ, endB, 1);
    if (ja[1] >= jb[1]) { top = ja; bottom = jb; } else { top = jb; bottom = ja; }

    // Tips: outermost points along x.
    ti = tip(xi, yi, -1);
    tj = tip(xj, yj, 1);

    // Contact-face curvature from the face points away from both junctions.
    fx = newArray(best); fy = newArray(best);
    for (k = 0; k < best; k++) { fx[k] = xi[(start + k) % ni]; fy[k] = yi[(start + k) % ni]; }
    face = faceCurvature(fx, fy);

    T = "Pair angles";
    if (!isOpen(T)) Table.create(T);
    row = Table.size(T);
    Table.set("plane", row, PLANE, T);
    names = newArray("top", "bottom");
    for (q = 0; q < 2; q++) {
        if (q == 0) jn = top; else jn = bottom;
        Table.set(names[q] + "_angle_in_i", row, jn[2], T);
        Table.set(names[q] + "_angle_in_j", row, jn[3], T);
        Table.set(names[q] + "_angle_outside", row, jn[4], T);
    }
    Table.set("tip_i_angle", row, ti[2], T);
    Table.set("tip_j_angle", row, tj[2], T);
    Table.set("tip_i_radius_um", row, ti[3], T);
    Table.set("tip_j_radius_um", row, tj[3], T);
    Table.set("face_chord_um", row, face[0], T);
    Table.set("face_radius_um", row, face[1], T);
    curvature = 0;
    if (face[1] > 0) curvature = 1 / face[1];  // NaN radius (straight face) fails the test
    Table.set("face_curvature_per_um", row, curvature, T);
    Table.set("face_arc_deg", row, face[2], T);
    Table.set("face_sagitta_um", row, face[3], T);
    bulge = bulgeName(face[4]);
    Table.set("face_bulge", row, bulge, T);
    Table.update(T);

    drawOverlay(top, bottom, ti, tj, face);
    if (output != "") Table.save(output, T);
    if (overlayPath != "") {
        run("Flatten");
        saveAs("PNG", overlayPath);
    }
}

// ------------------------------------------------------------ outlines

// Outline of the largest region with this label, smoothed and resampled every
// DS um, in um with y pointing up. Returned as one array: x values, then y values.
function outlineOf(label) {
    run("Select None");
    setThreshold(label, label);
    roiManager("reset");
    run("Analyze Particles...", "size=0 pixel include add");
    n = roiManager("count");
    if (n == 0) exit("no pixels with label " + label);
    best = 0; bestArea = -1;
    for (k = 0; k < n; k++) {
        roiManager("select", k);
        a = getValue("Area");
        if (a > bestArea) { bestArea = a; best = k; }
    }
    roiManager("select", best);
    run("Interpolate", "interval=" + (DS / PX));
    getSelectionCoordinates(xs, ys);
    n = xs.length;
    if (abs(xs[n - 1] - xs[0]) < 1e-6 && abs(ys[n - 1] - ys[0]) < 1e-6) n = n - 1;  // closing duplicate
    out = newArray(2 * n);
    for (k = 0; k < n; k++) { out[k] = xs[k] * PX; out[n + k] = -ys[k] * PX; }
    roiManager("reset");
    resetThreshold();
    run("Select None");
    run("Clear Results");
    return out;
}

function sharedWith(xa, ya, xb, yb) {
    out = newArray(xa.length);
    t2 = TOL * TOL;
    for (k = 0; k < xa.length; k++) {
        out[k] = false;
        for (m = 0; m < xb.length; m++) {
            dx = xa[k] - xb[m];
            if (dx * dx < t2) {
                dy = ya[k] - yb[m];
                if (dx * dx + dy * dy < t2) { out[k] = true; m = xb.length; }
            }
        }
    }
    return out;
}

function nearest(x, y, xs, ys) {
    best = 0; bd = 1e30;
    for (m = 0; m < xs.length; m++) {
        d = (xs[m] - x) * (xs[m] - x) + (ys[m] - y) * (ys[m] - y);
        if (d < bd) { bd = d; best = m; }
    }
    return best;
}

// Points of a closed outline from index k0 in direction step, over REACH um.
// Returned as one array: x values, then y values.
function walk(xs, ys, k0, step) {
    n = floor(REACH / DS) + 2;
    out = newArray(2 * n);
    for (k = 0; k < n; k++) {
        idx = ((k0 + step * k) % xs.length + xs.length) % xs.length;
        out[k] = xs[idx]; out[n + k] = ys[idx];
    }
    return out;
}

// ------------------------------------------------------------ fits

// Tangent where a branch starts, from a quadratic fitted SKIP to REACH um
// along it, in a frame along the branch's mean direction. Returns
// (tx, ty, local radius).
function branchTangent(b) {
    n = b.length / 2;
    s = 0; qx = newArray(0); qy = newArray(0);
    for (k = 1; k < n; k++) {
        s += sqrt(pow(b[k] - b[k - 1], 2) + pow(b[n + k] - b[n + k - 1], 2));
        if (s >= SKIP && s <= REACH) {
            qx = Array.concat(qx, b[k] - b[0]);
            qy = Array.concat(qy, b[n + k] - b[n]);
        }
    }
    if (qx.length < 5) exit("a branch is too short to fit");
    Array.getStatistics(qx, mn, mx, mx_mean); Array.getStatistics(qy, mn, mx, my_mean);
    norm = sqrt(mx_mean * mx_mean + my_mean * my_mean);
    cx = mx_mean / norm; cy = my_mean / norm;  // along the branch
    nx = -cy; ny = cx;                        // across it
    along = newArray(qx.length); across = newArray(qx.length);
    for (k = 0; k < qx.length; k++) {
        along[k] = qx[k] * cx + qy[k] * cy;
        across[k] = qx[k] * nx + qy[k] * ny;
    }
    Fit.doFit("2nd Degree Polynomial", along, across);
    slope = Fit.p(1); c2 = Fit.p(2);
    tx = cx + slope * nx; ty = cy + slope * ny;
    tn = sqrt(tx * tx + ty * ty);
    if (c2 != 0) radius = pow(1 + slope * slope, 1.5) / abs(2 * c2); else radius = 1e30;
    return newArray(tx / tn, ty / tn, radius);
}

function direction(t) {
    return atan2(t[1], t[0]) * 180 / PI;
}

function ccw(a, b) {
    d = b - a;
    return d - 360 * floor(d / 360);
}

// Junction at outline i's index k, where `step` leaves the face. Returns
// (x, y, angle in i, angle in j, angle outside, face, free i, free j tangent angles).
function junction(xi, yi, xj, yj, sharedJ, k, step) {
    x = xi[k]; y = yi[k];
    tf = branchTangent(walk(xi, yi, k, -step));
    ti = branchTangent(walk(xi, yi, k, step));
    kj = nearest(x, y, xj, yj);
    look = maxOf(floor(1.0 / DS), 2);
    plus = 0; minus = 0;
    for (m = 1; m < look; m++) {
        if (sharedJ[(kj + m) % xj.length]) plus++;
        if (sharedJ[((kj - m) % xj.length + xj.length) % xj.length]) minus++;
    }
    if (plus <= minus) dirJ = 1; else dirJ = -1;
    tj = branchTangent(walk(xj, yj, kj, dirJ));
    f = direction(tf); a = direction(ti); b = direction(tj);
    if (ccw(f, a) < ccw(f, b)) { inI = ccw(f, a); inJ = ccw(b, f); outside = ccw(a, b); }
    else { inI = ccw(a, f); inJ = ccw(f, b); outside = ccw(b, a); }
    return newArray(x, y, inI, inJ, outside, f, a, b);
}

// Tip of a cell: its outermost point along x (sign -1: leftmost). Returns
// (x, y, angle between the sides, circle radius, side 1 and side 2 tangent angles).
function tip(xs, ys, sign) {
    k = 0;
    for (m = 1; m < xs.length; m++) if (sign * xs[m] > sign * xs[k]) k = m;
    s1 = branchTangent(walk(xs, ys, k, 1));
    s2 = branchTangent(walk(xs, ys, k, -1));
    angle = acos(maxOf(-1, minOf(1, s1[0] * s2[0] + s1[1] * s2[1]))) * 180 / PI;
    w1 = walk(xs, ys, k, 1); w2 = walk(xs, ys, k, -1);
    n = w1.length / 2;
    px = newArray(2 * n - 1); py = newArray(2 * n - 1);
    for (m = 0; m < n; m++) {
        px[m] = w2[n - 1 - m] / PX; py[m] = -w2[2 * n - 1 - m] / PX;
        if (m > 0) { px[n - 1 + m] = w1[m] / PX; py[n - 1 + m] = -w1[n + m] / PX; }
    }
    circle = fitCircle(px, py);
    radius = circle[2];
    if (radius < 0) radius = NaN;
    return newArray(xs[k], ys[k], angle, radius, direction(s1), direction(s2));
}

// Circle through points given in pixels (Edit > Selection > Fit Circle).
// Returns (center x, center y, radius) in um with y up; radius -1 if the
// points lie within a quarter pixel of a straight line (Fit Circle refuses those).
function fitCircle(px, py) {
    n = px.length;
    lx = px[n - 1] - px[0]; ly = py[n - 1] - py[0];
    ll = sqrt(lx * lx + ly * ly);
    dev = 0;
    for (k = 0; k < n; k++) dev = maxOf(dev, abs((px[k] - px[0]) * ly - (py[k] - py[0]) * lx) / ll);
    if (n < 3 || dev < 0.25) return newArray(0, 0, -1);
    makeSelection("point", px, py);
    run("Fit Circle");
    getSelectionBounds(bx, by, bw, bh);
    run("Select None");
    return newArray((bx + bw / 2) * PX, -(by + bh / 2) * PX, (bw + bh) / 4 * PX);
}

// Chord, radius (NaN = straight), arc angle, sagitta and bulge code (1 into j, -1
// into i, 0 flat, 2 S-shaped) of the contact face.
function faceCurvature(fx, fy) {
    n = fx.length;
    chord = sqrt(pow(fx[n - 1] - fx[0], 2) + pow(fy[n - 1] - fy[0], 2));
    ux = (fx[n - 1] - fx[0]) / chord; uy = (fy[n - 1] - fy[0]) / chord;
    offMax = -1e30; offMin = 1e30;
    for (k = 0; k < n; k++) {
        off = (fx[k] - fx[0]) * (-uy) + (fy[k] - fy[0]) * ux;
        offMax = maxOf(offMax, off); offMin = minOf(offMin, off);
    }
    sagitta = maxOf(abs(offMax), abs(offMin));
    s = 0; px = newArray(0); py = newArray(0);
    total = 0;
    for (k = 1; k < n; k++) total += sqrt(pow(fx[k] - fx[k - 1], 2) + pow(fy[k] - fy[k - 1], 2));
    for (k = 1; k < n - 1; k++) {
        s += sqrt(pow(fx[k] - fx[k - 1], 2) + pow(fy[k] - fy[k - 1], 2));
        if (s >= SKIP && s <= total - SKIP) {
            px = Array.concat(px, fx[k] / PX);
            py = Array.concat(py, -fy[k] / PX);
        }
    }
    circle = fitCircle(px, py);
    radius = circle[2];
    if (radius <= 0 || chord / (2 * radius) < sin(PI / 180)) {  // straight, or an arc under 2 degrees
        arc = 0; bulge = 0; radiusOut = NaN;
        if (radius > 0) { arc = 2 * asin(chord / (2 * radius)) * 180 / PI; radiusOut = radius; }
    } else {
        arc = 2 * asin(minOf(chord / (2 * radius), 1)) * 180 / PI;
        mid = floor(n / 2);
        if (circle[0] - fx[mid] < 0) bulge = 1; else bulge = -1;  // bulges away from its center
        radiusOut = radius;
    }
    if (offMax > 0.2 && offMin < -0.2) bulge = 2;
    return newArray(chord, radiusOut, arc, sagitta, bulge, circle[0], circle[1]);
}

function bulgeName(code) {
    if (code == 1) return "into j";
    if (code == -1) return "into i";
    if (code == 2) return "S-shaped";
    return "flat";
}

// ------------------------------------------------------------ overlay

function ray(x, y, deg, len, color) {
    setColor(color);
    Overlay.drawLine(x / PX, -y / PX, (x + len * cos(deg * PI / 180)) / PX, -(y + len * sin(deg * PI / 180)) / PX);
    Overlay.add;
}

function drawOverlay(top, bottom, ti, tj, face) {
    Overlay.remove;
    if (bitDepth() != 24) setMinAndMax(0, maxOf(CELL_I, CELL_J) + 1);  // labels 1 and 2 show as gray
    setColor("white");
    for (q = 0; q < 2; q++) {
        if (q == 0) jn = top; else jn = bottom;
        ray(jn[0], jn[1], jn[5], 3, "yellow");
        ray(jn[0], jn[1], jn[6], 3, "cyan");
        ray(jn[0], jn[1], jn[7], 3, "magenta");
        Overlay.drawString(d2s(jn[2], 0) + " / " + d2s(jn[3], 0), jn[0] / PX + 5, -jn[1] / PX);
    }
    ray(ti[0], ti[1], ti[4], 3, "cyan"); ray(ti[0], ti[1], ti[5], 3, "cyan");
    ray(tj[0], tj[1], tj[4], 3, "magenta"); ray(tj[0], tj[1], tj[5], 3, "magenta");
    if (face[1] > 0 && face[1] < 1000) {  // false for NaN
        r = face[1] / PX;
        makeOval(face[5] / PX - r, -face[6] / PX - r, 2 * r, 2 * r);
        Overlay.addSelection("orange");
        run("Select None");
    }
    Overlay.show;
}
