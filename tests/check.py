"""Self-check for the slicer. Run: python3 tests/check.py"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "sprite-stacking" / "scripts"))
from views_to_slices import (  # noqa: E402
    bevel_occ,
    build_html_viewer,
    build_preview,
    compute_normals,
    detect_emissive,
    find_views,
    remove_background,
    thin_runs,
    views_to_slices,
)
from articulate import (  # noqa: E402
    MAT_CHROME,
    MAT_GLASS,
    MAT_MATTE,
    MAT_SATIN,
    VoxelVolume,
    build_rig_viewer,
    export_decal,
    export_part,
    write_rig_manifest,
)

RED, DRK, TYR, BARK, LEAF = (210, 40, 50), (40, 50, 70), (30, 30, 34), (110, 70, 40), (60, 150, 70)


def view(w, h, rects):
    a = np.zeros((h, w, 4), np.uint8)
    for x0, y0, x1, y1, c in rects:
        a[y0:y1, x0:x1] = (*c, 255)
    return a


def outlined(v):
    h, w = v.shape[:2]
    o = np.zeros((h + 2, w + 2, 4), np.uint8)
    o[1:-1, 1:-1] = v
    m = o[..., 3] > 0
    p = np.pad(m, 1)
    o[~m & (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])] = (15, 15, 20, 255)
    return o


def sheet(views, scale=8, gap=40):
    views = [outlined(v) for v in views]
    w = sum(v.shape[1] * scale for v in views) + gap * (len(views) + 1)
    h = max(v.shape[0] * scale for v in views) + gap * 2
    out = Image.new("RGBA", (w, h), (250, 250, 250, 255))
    x = gap
    for v in views:
        im = Image.fromarray(v).resize((v.shape[1] * scale, v.shape[0] * scale), Image.NEAREST)
        out.paste(im, (x, (h - im.height) // 2), im)
        x += im.width + gap
    return np.array(out.convert("RGB").convert("RGBA"))


# Car: 24 wide, 48 long, 18 tall; nose down in TOP, left in SIDE. Cabin agrees across views.
L, W = 48, 24
car_top = view(W, L, [(0, 0, W, L, RED), (4, 10, W - 4, 38, DRK)])
car_side = view(L, 18, [(0, 7, L, 15, RED), (10, 1, 37, 7, DRK), (5, 13, 13, 18, TYR), (35, 13, 43, 18, TYR)])
car_front = view(W, 18, [(0, 7, W, 15, RED), (4, 1, W - 4, 7, DRK), (1, 13, 4, 18, TYR), (W - 4, 13, W - 1, 18, TYR)])
car = [car_top, car_side, car_front, car_front.copy()]

# Tree: round-ish canopy, taller than wide; aspect ratio alone picks the side view as TOP.
tree_top = view(20, 20, [(2, 2, 18, 18, LEAF)])
tree_side = view(20, 40, [(2, 0, 18, 26, LEAF), (8, 26, 12, 40, BARK)])
tree = [tree_top, tree_side, tree_side.copy(), tree_side.copy()]


def box(v):
    """Size on the sheet: alpha bbox, plus the 1px outline, at 8x."""
    ys, xs = np.nonzero(v[..., 3])
    return ((np.ptp(ys) + 3) * 8, (np.ptp(xs) + 3) * 8)


# 1. View order: in reading order, shuffled, and a tall prop.
for name, views, order in (("car", car, [0, 1, 2, 3]), ("car shuffled", car, [1, 2, 0, 3]), ("tree", tree, [0, 1, 2, 3])):
    found = find_views(remove_background(sheet([views[i] for i in order])))
    top, side = found[0].shape[:2], found[1].shape[:2]
    want_top, want_side = (box(views[0]), box(views[1]))
    assert top == want_top, f"{name}: TOP is {top}, want {want_top}"
    assert side == want_side, f"{name}: SIDE is {side}, want {want_side}"

# 2. No body-colour stripe on the cabin walls (slices above the body).
vol, _ = views_to_slices(sheet(car), slices=36)
red = (vol[..., 0] > 150) & (vol[..., 1] < 80) & (vol[..., 3] > 0)
cabin = slice(25, 36)
assert red[cabin].sum() == 0, f"{red[cabin].sum()} body-red pixels on cabin slices"

# 3. No black voxels under an overhang: a cap on a thin stem over a wide base plate.
cap_side = view(24, 24, [(0, 0, 24, 10, RED), (9, 10, 15, 20, BARK), (0, 20, 24, 24, LEAF)])
mush = [view(24, 24, [(0, 0, 24, 24, RED)]), cap_side, cap_side.copy(), cap_side.copy()]
vol, _ = views_to_slices(sheet(mush), slices=26, order="reading")
dark = (vol[..., :3].astype(int).sum(-1) < 60) & (vol[..., 3] > 0)
assert dark.sum() == 0, f"{dark.sum()} black voxels under the cap"

# 4. --round: a thin tower on a wide disc base carves round, not square.
yy, xx = np.mgrid[0:24, 0:24]
disc = view(24, 24, [])
disc[(yy - 11.5) ** 2 + (xx - 11.5) ** 2 < 144] = (*RED, 255)
tower_side = view(24, 30, [(8, 0, 16, 26, RED), (0, 26, 24, 30, LEAF)])
tower = [disc, tower_side, tower_side.copy(), tower_side.copy()]
for round_, want_corner in ((False, True), (True, False)):
    vol, _ = views_to_slices(sheet(tower), slices=32, order="reading", round_=round_)
    mid = vol[16, ..., 3] > 0
    ys, xs = np.nonzero(mid)
    corner = mid[ys.min(), xs.min()]
    assert corner == want_corner, f"round={round_}: tower corner filled={corner}"

# 5. 1px posts are flagged (they blink when rotated); 2px posts and plain domes are not.
def posts(width):
    v = np.zeros((12, 12, 12, 4), np.uint8)
    v[:2, 2:10, 2:10] = (*BARK, 255)  # base
    v[2:10, 2 : 2 + width, 2 : 2 + width] = (*BARK, 255)
    v[2:10, 10 - width : 10, 10 - width : 10] = (*BARK, 255)
    v[10:, 2:10, 2:10] = (*RED, 255)  # roof
    return v

assert thin_runs(posts(1)) == [(2, 9)], thin_runs(posts(1))
assert thin_runs(posts(2)) == []

# 6. 3D normals: shape & alpha match occupancy, top roof points +Z, empty stays 0.
box_vol = np.zeros((10, 12, 12, 4), np.uint8)
box_vol[1:9, 2:10, 2:10] = (*DRK, 255)
norms = compute_normals(box_vol)
assert norms.shape == box_vol.shape
assert np.array_equal(norms[..., 3] > 0, box_vol[..., 3] > 0)
assert norms[8, 6, 6, 2] > 200, f"top center normal z={norms[8, 6, 6, 2]}, expected >200"
assert norms[0, 6, 6, 3] == 0

# 7. Auto-emissive: detects small bright accents, excludes dominant bright body, handles empty.
box_vol[4:6, 2, 4:6] = (255, 245, 160, 255)  # headlights
em = detect_emissive(box_vol)
assert (em[4:6, 2, 4:6, 3] > 0).all(), "expected headlights to be marked emissive"
assert (em[8, 6, 6, 3] == 0), "dark body should not be emissive"

bright_body = np.zeros((10, 12, 12, 4), np.uint8)
bright_body[1:9, 2:10, 2:10] = (250, 250, 250, 255)
assert (detect_emissive(bright_body)[..., 3] == 0).all(), "dominant white body must not glow"
assert (detect_emissive(np.zeros((4, 4, 4, 4), np.uint8))[..., 3] == 0).all()

# 8. Viewer HTML embeds live lighting, Living Diorama Scene, Weather, and Play mode controls.
import json as _json
import tempfile
with tempfile.TemporaryDirectory() as td:
    html_path = Path(td) / "viewer.html"
    build_html_viewer(box_vol, [box_vol[0]] * 4, html_path, "Check")
    viewer_html = html_path.read_text(encoding="utf-8")
for needle in (
    'data-mode="scene"',
    'data-scene="street"',
    'data-scene="island"',
    'data-mode="play"',
    'data-toy="drive"',
    'data-toy="wind"',
    'data-toy="shatter"',
    'data-drive-world="street"',
    'data-weather="rain"',
    'data-weather="snow"',
    'id="timeRange"',
    'id="sunRange"',
    'id="propInput"',
    'id="recordBtn"',
    'buildDemoStripCanvas',
    'drawWetReflection',
    'snowMask',
    'getCachedPropSprite',
):
    assert needle in viewer_html, f"missing {needle} in viewer HTML"

# 9. Articulated multi-part rig export writes trimmed slices, normals, emissive, materials, and valid rig.json.
with tempfile.TemporaryDirectory() as td:
    v = VoxelVolume(20, 20, 14)
    v.rrect_prism(2, 17, 2, 17, 1, 10, r=4.0, col=(180, 176, 170), taper_bottom=2.0, material=MAT_SATIN)
    v.rrect_prism(2, 17, 2, 17, 10, 12, r=4.0, col=(230, 200, 150), wall=2.0, material=MAT_CHROME)
    v.box(5, 14, 5, 14, 10, 10, (18, 20, 26), material=MAT_GLASS)
    v.engrave(2, 3, 5, 14, 3, 8, (40, 40, 46), axis="y", step=3, width=1, material=MAT_MATTE)
    v.apply_patina((140, 74, 42), x0=15, x1=17, threshold=0.45, seed=3)
    v.foliage_tuft(14, 4, 12, 3, 2, 1, (84, 104, 42), seed=7)
    v.set(9, 17, 6, (255, 240, 200), emissive=True)
    # Check hollow bezel center stays open above glass
    assert not v.occ[12, 9, 9], "rrect_prism hollow bezel filled its center"
    assert v.mat[11, 2, 9] == MAT_CHROME, "chrome bezel material not set"
    assert v.mat[10, 9, 9] == MAT_GLASS, "glass center material not set"
    # Check bevel_edges trims a 3-axis outer box corner without eroding flat interior faces
    vb = VoxelVolume(10, 10, 10)
    vb.box(2, 7, 2, 7, 2, 7, (120, 120, 120))
    vb.bevel_edges(1)
    assert not vb.occ[2, 2, 2], "bevel_edges failed to trim outer 3-axis corner"
    assert vb.occ[4, 4, 2], "bevel_edges eroded a flat face voxel"
    v.shade_surface()
    m = export_part(v, Path(td), "shell", pivot=(9.5, 9.5, 1.0), axis="z")
    decal_img = np.zeros((10, 10, 4), np.uint8)
    decal_img[2:8, 2:8] = (240, 232, 210, 255)
    d_meta = export_decal(
        decal_img, Path(td), "screen", origin=(5.0, 5.0, 10.6), u_axis=(1.0, 0.0, 0.0), v_axis=(0.0, 1.0, 0.0),
        emissive=True, thickness=2, part="shell",
    )
    rig_p = write_rig_manifest(Path(td), [m], (20, 20, 14), decals=[d_meta])
    rig = _json.loads(rig_p.read_text())
    assert rig["parts"][0]["materials"] == "shell_materials.png"
    assert rig["decals"][0]["image"] == "screen_decal.png" and rig["decals"][0]["emissive"] is True
    for fn in ("shell_slices.png", "shell_normals.png", "shell_emissive.png", "shell_materials.png", "screen_decal.png"):
        assert (Path(td) / fn).exists(), f"missing {fn}"
    # Verify default matte-only volume omits materials.png cleanly
    m_plain = export_part(vb, Path(td), "plain")
    assert "materials" not in m_plain and not (Path(td) / "plain_materials.png").exists()

    # 10. Standalone 3D articulated rig viewer embeds slices/normals/emissive/materials/decals and rig controls.
    rig_html_path = Path(td) / "rig_viewer.html"
    build_rig_viewer(rig_p, rig_html_path, title="Test Rig")
    rig_html = rig_html_path.read_text(encoding="utf-8")
    for needle in (
        '"title": "Test Rig"',
        '"slicesUri": "data:image/png;base64,',
        '"normalsUri": "data:image/png;base64,',
        '"emissiveUri": "data:image/png;base64,',
        '"materialsUri": "data:image/png;base64,',
        '"imageUri": "data:image/png;base64,',
        'drawProjectedDecal',
        'buildDemoRig',
        'id="rigDirInput"',
        'id="recordBtn"',
        'id="partsList"',
        'id="explodeRange"',
        'id="animBtn"',
        'id="stageBtn"',
    ):
        assert needle in rig_html, f"missing {needle} in 3D rig viewer HTML"

# 11. --bevel trims 3-axis outer corners while preserving flat faces and 1px thin posts/antennas.
occ_test = np.zeros((10, 10, 10), dtype=bool)
occ_test[1:7, 2:8, 2:8] = True  # solid 6x6x6 cube
occ_test[7:10, 5, 5] = True     # 1px thin antenna on top
bev = bevel_occ(occ_test, passes=1)
assert not bev[1, 2, 2], "bevel_occ failed to trim outer 3-axis cube corner"
assert bev[1, 4, 4], "bevel_occ eroded flat bottom face"
assert bev[9, 5, 5], "bevel_occ eroded 1px thin antenna tip"
vol_raw, _ = views_to_slices(sheet(car), slices=20, bevel=0)
vol_bev, views_bev = views_to_slices(sheet(car), slices=20, bevel=1)
assert (vol_bev[..., 3] > 0).sum() < (vol_raw[..., 3] > 0).sum(), "bevel=1 did not chamfer carved hull"

# 12. Upgraded --preview check.png renders 4 views + 1:1 light/dark delivery tiles + 8-angle seam sweep.
with tempfile.TemporaryDirectory() as td:
    prev_p = Path(td) / "check.png"
    build_preview(vol_bev, views_bev, prev_p)
    prev_arr = np.array(Image.open(prev_p).convert("RGB"))
    assert prev_arr.shape[0] >= 240 and prev_arr.shape[1] >= 400, f"unexpected preview size {prev_arr.shape}"
    dark_swatch = (prev_arr[..., 0] < 24) & (prev_arr[..., 1] < 24) & (prev_arr[..., 2] < 30)
    assert dark_swatch.sum() > 2000, "missing 1:1 dark delivery-size swatch in check.png"

print("ok")
