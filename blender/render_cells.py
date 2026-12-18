"""Render cell meshes in Blender: the whole segmentation, or one cell pair.

Runs inside Blender or with the `bpy` module (pip install bpy):

    # every cell from mesh_3d.py, colored by its two-color class
    python blender/render_cells.py results/1_meshes/cells.obj -o results/1_render.png

    # a pair from angles_3d.py, seen face-on to both cutting planes
    python blender/render_cells.py results/pair_87_111_cell_*.stl \\
        --frame results/pair_87_111_frame.json -o results/pair_87_111.png

    # chosen cells in their own colors, the rest gray and see-through, with the
    # spots that segment_3d.py --spots found drawn as small spheres
    python blender/render_cells.py results/meshes/cells.obj --color 3,4=#E69F00 \\
        --color 6,7=#56B4E9 --others "#808080" --alpha 0.45 \\
        --spots results/x_green_spots.csv -o results/x_render.png

With --frame, two images are written: `<out>_thin_view.png` looks straight at
the thin cutting plane (like a sagittal view) and `<out>_wide_view.png` at the
wide one (like a dorsal view), with the pair axis running left to right.
Inside Blender use `blender -b -P blender/render_cells.py -- <args>`. Add --blend
to also save the scene. 1 Blender unit = 1 µm; z is depth into the stack.
"""

import argparse
import colorsys
import csv
import json
import math
import re
import sys
from pathlib import Path

import bpy
import bmesh  # after bpy: the pip bpy module registers bmesh on import
from mathutils import Matrix, Vector

CLASS_COLORS = {
    "magenta_only": (0.85, 0.12, 0.85, 1.0),
    "green_only": (0.12, 0.85, 0.2, 1.0),
    "both": (0.95, 0.95, 0.95, 1.0),
    "neither": (0.4, 0.4, 0.4, 1.0),
}
GREEN = CLASS_COLORS["green_only"]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meshes", type=Path, nargs="+", help="cells.obj from mesh_3d.py, or STL files")
    ap.add_argument("-o", "--out", type=Path, help="rendered PNG (default: next to the first mesh)")
    ap.add_argument("--frame", type=Path, help="_frame.json from angles_3d.py: render the two plane views")
    ap.add_argument("--blend", type=Path, help="also save the scene as this .blend file")
    ap.add_argument("--size", type=int, nargs=2, default=[1400, 1000], metavar=("W", "H"))
    ap.add_argument("--samples", type=int, default=32, help="Cycles samples")
    ap.add_argument("--view", type=float, nargs=2, default=[35.0, 50.0], metavar=("ELEV", "AZIM"),
                    help="without --frame: camera elevation and azimuth in degrees")
    ap.add_argument("--color", action="append", default=[], metavar="IDS=HEX",
                    help="draw these cell ids in this color, e.g. 3,4=#E69F00 (repeatable)")
    ap.add_argument("--color-by-id", action="store_true",
                    help="give every cell id its own fixed color (the same as track_3d.py's figure), "
                         "e.g. for meshes of <name>_tNN_tracks.tif, where the id is the track")
    ap.add_argument("--others", metavar="HEX", help="color for cells not named by --color "
                                                    "(default: their two-color class)")
    ap.add_argument("--alpha", type=float, default=1.0, help="opacity of the cells (1 = solid)")
    ap.add_argument("--spots", type=Path, help="spots CSV from segment_3d.py --spots: drawn as spheres")
    ap.add_argument("--spot-radius", type=float, default=0.3, help="sphere radius, µm")
    ap.add_argument("--spot-color", default="#33FF4D", metavar="HEX")
    return ap.parse_args(argv)


def hex_rgba(text):
    h = text.lstrip("#")
    # Blender colors are linear; convert from sRGB so the hex code looks as written.
    srgb = [int(h[k:k + 2], 16) / 255 for k in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (*lin, 1.0)


def color_rules(p):
    rules = {}
    for item in p.color:
        ids, hexcode = item.split("=")
        for i in ids.split(","):
            rules[int(i)] = (f"color_{hexcode.lstrip('#')}", hex_rgba(hexcode))
    return rules


def material(name, rgba, alpha=1.0, emission=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.5
    bsdf.inputs["Alpha"].default_value = alpha
    if emission:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def id_rgba(cid):
    """Fixed color per id: hues spaced by the golden ratio (matches track_3d.id_color)."""
    r, g, b = colorsys.hsv_to_rgb((cid * 0.618034) % 1.0, 0.6, 0.95)
    return hex_rgba(f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}")


def class_color(obj_name):
    for key, rgba in CLASS_COLORS.items():
        if obj_name.endswith(key):
            return key, rgba
    return "green_only", GREEN  # single-cell STLs: the pair is drawn green


def import_meshes(paths, p):
    for path in paths:
        if path.suffix.lower() == ".stl":
            bpy.ops.wm.stl_import(filepath=str(path))
        else:
            # Keep the file's axes: x, y in the image plane, z along the stack.
            bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    cells = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    rules = color_rules(p)
    for o in cells:
        key, rgba = class_color(o.name)
        m = re.search(r"cell_(\d+)", o.name)
        cid = int(m.group(1)) if m else None
        if cid in rules:
            key, rgba = rules[cid]
        elif p.color_by_id and cid is not None:
            key, rgba = f"id_{cid}", id_rgba(cid)
        elif p.others:
            key, rgba = "others", hex_rgba(p.others)
        o.data.materials.clear()
        o.data.materials.append(material(key, rgba, p.alpha))
        for poly in o.data.polygons:
            poly.use_smooth = True
    return cells


def add_spots(path, radius, rgba):
    """All spots as one mesh of small icospheres at their (x, y, z) positions in µm."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    bm = bmesh.new()
    for r in rows:
        at = Matrix.Translation((float(r["x_um"]), float(r["y_um"]), float(r["z_um"])))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius, matrix=at)
    mesh = bpy.data.meshes.new("spots")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("spots", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material("spots", rgba, 1.0, emission=2.0))
    for poly in mesh.polygons:
        poly.use_smooth = True
    print(f"{len(rows)} spots from {path.name}")
    return obj


def vertices(cells):
    """All vertex positions in world space (the cells are imported untransformed)."""
    out = []
    for o in cells:
        co = [0.0] * (3 * len(o.data.vertices))
        o.data.vertices.foreach_get("co", co)
        out.extend(o.matrix_world @ Vector(co[k:k + 3]) for k in range(0, len(co), 3))
    return out


def bounds(cells):
    corners = [o.matrix_world @ Vector(c) for o in cells for c in o.bound_box]
    lo = Vector([min(c[i] for c in corners) for i in range(3)])
    hi = Vector([max(c[i] for c in corners) for i in range(3)])
    return (lo + hi) / 2, (hi - lo).length / 2


def setup_scene(p):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    # A dim gray world lights the sides facing away from the sun; the film stays black.
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.25, 0.25, 0.25, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    scene.render.film_transparent = True
    scene.world = world
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = p.samples
    scene.render.resolution_x, scene.render.resolution_y = p.size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"  # transparent film composited on black
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    scene.collection.objects.link(sun)
    return scene, cam, sun


def aim(cam, sun, center, view_dir, up, distance):
    """Camera at center - view_dir * distance looking along view_dir, with `up` up."""
    view_dir, up = view_dir.normalized(), up.normalized()
    right = view_dir.cross(up).normalized()
    up = right.cross(view_dir)
    # Blender cameras look down their local -Z with local +Y up.
    cam.matrix_world = Matrix((
        (right.x, up.x, -view_dir.x, 0), (right.y, up.y, -view_dir.y, 0),
        (right.z, up.z, -view_dir.z, 0), (0, 0, 0, 1)))
    cam.location = center - view_dir * distance
    # Light from over the camera's shoulder.
    light_dir = (view_dir - 0.5 * up + 0.3 * right).normalized()
    sun.rotation_euler = (-light_dir).to_track_quat("Z", "Y").to_euler()


def render(scene, path):
    scene.render.filepath = str(path.resolve())
    bpy.ops.render.render(write_still=True)
    print(f"rendered -> {path}")


def main():
    p = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cells = import_meshes(p.meshes, p)
    center, radius = bounds(cells)
    if p.spots:
        add_spots(p.spots, p.spot_radius, hex_rgba(p.spot_color))
    scene, cam, sun = setup_scene(p)
    out = p.out or p.meshes[0].with_name(p.meshes[0].stem + "_render.png")

    if p.frame:
        fr = {k: Vector(v) for k, v in json.loads(p.frame.read_text()).items()}
        cam.data.type = "ORTHO"
        cam.data.clip_end = radius * 20
        center = fr["origin"]
        verts = [v - center for v in vertices(cells)[::10]]
        for name, look, up in (("thin", fr["wide"], fr["thin"]), ("wide", fr["thin"], fr["wide"])):
            # Fit the pair: extent along the pair axis (horizontal) and `up` (vertical).
            w = 2 * max(abs(v.dot(fr["axis"])) for v in verts)
            h = 2 * max(abs(v.dot(up)) for v in verts)
            cam.data.ortho_scale = 1.1 * max(w, h * p.size[0] / p.size[1])
            # Camera right = look x up must be the pair axis (cell i left, cell j right).
            if look.cross(up).dot(fr["axis"]) < 0:
                look = -look
            aim(cam, sun, center, look, up, radius * 4)
            render(scene, out.with_name(f"{out.stem}_{name}_view.png"))
    else:
        elev, azim = (math.radians(a) for a in p.view)
        # The stack's z points into the sample, so look from negative z (the coverslip side).
        look = -Vector((math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), -math.sin(elev)))
        cam.data.lens = 50
        cam.data.clip_end = radius * 20
        distance = radius / math.tan(cam.data.angle / 2) * 1.05
        aim(cam, sun, center, look, Vector((0, 0, -1)), distance)
        render(scene, out)
    if p.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(p.blend.resolve()))
        print(f"saved {p.blend}")


if __name__ == "__main__":
    main()
