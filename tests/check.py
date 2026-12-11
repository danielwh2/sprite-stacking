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
    check_view_alignment,
    compute_normals,
    detect_emissive,
    find_views,
    remove_background,
    strip_outline,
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
    build_spinning_wheel,
    carve_wheel_wells,
    export_decal,
    export_part,
    pack_rig_atlas,
    render_rig_preview,
    validate_rig,
    write_rig_manifest,
)
from vfx import BUILDERS as VFX_BUILDERS, export_vfx_pack  # noqa: E402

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
import re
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

# 13. Static community gallery (docs/) manifest, strip divisibility, and bundle integrity (when site checkout is present).
docs_dir = Path(__file__).resolve().parents[1] / "docs"
if (docs_dir / "gallery.json").exists():
    gallery = _json.loads((docs_dir / "gallery.json").read_text(encoding="utf-8"))
    sprites = gallery.get("sprites", [])
    assert len(sprites) >= 8, f"expected starter sprites in docs/gallery.json, got {len(sprites)}"
    seen_slugs = set()
    for sp in sprites:
        slug = sp["slug"]
        assert slug not in seen_slugs, f"duplicate gallery slug {slug}"
        seen_slugs.add(slug)
        sh_p = docs_dir / sp["sheet"]
        assert sh_p.exists(), f"missing gallery sheet {sh_p}"
        with Image.open(sh_p) as im:
            sw, sh = im.size
        assert sw % sp["slices"] == 0, f"{slug}: {sw} not divisible by {sp['slices']}"
        assert sw // sp["slices"] == sp["sliceWidth"] and sh == sp["sliceHeight"]
        if sp.get("emissive"):
            em_p = docs_dir / sp["emissive"]
            assert em_p.exists(), f"missing emissive for {slug}"
            with Image.open(em_p) as eim:
                assert eim.size == (sw, sh), f"invalid emissive for {slug}"
    gallery_html = (docs_dir / "gallery.html").read_text(encoding="utf-8")
    for needle in ('id="grid"', 'id="inspectModal"', 'id="submitModal"', 'id="inspectThemeBtn"', 'gallery-data.js', 'stack.js'):
        assert needle in gallery_html, f"missing {needle} in docs/gallery.html"
    landing_html = (docs_dir / "index.html").read_text(encoding="utf-8")
    for needle in ('gallery-data.js', 'stack.js', '/gallery#submit', 'npx skills add danielwh2/sprite-stacking'):
        assert needle in landing_html, f"missing {needle} in docs/index.html"
    for page, path, card in ((landing_html, "/", "og.png"), (gallery_html, "/gallery", "og-gallery.png")):
        assert f'rel="canonical" href="https://sprite-stacking.dev{path}"' in page, f"canonical missing for {path}"
        assert f'content="https://sprite-stacking.dev/{card}"' in page, f"share card missing for {path}"
        assert "fonts.googleapis" not in page, f"{path} still loads Google Fonts"
        with Image.open(docs_dir / card) as og:
            assert og.size == (1200, 630), f"{card} is {og.size}, share cards are 1200x630"
    for asset in ("icon.svg", "apple-touch-icon.png", "icon-512.png", "robots.txt", "sitemap.xml", "site.webmanifest", "404.html", "fonts/geist-pixel.woff2", "fonts/geist-mono.woff2"):
        assert (docs_dir / asset).exists(), f"missing docs/{asset}"
    landing_slugs = re.findall(r'(?<!dir: )"([a-z0-9-]+)"', re.search(r"const HERO = \[(.*?)\];[\s\S]*?const CARDS = \[(.*?)\];", landing_html).group(0))
    assert set(landing_slugs) <= seen_slugs, f"landing references unknown sprites {set(landing_slugs) - seen_slugs}"
    bundle_js = (docs_dir / "gallery-data.js").read_text(encoding="utf-8")
    assert "window.GALLERY_SPRITES =" in bundle_js and sprites[0]["slug"] in bundle_js

# 14. Articulated vehicle helpers: carve_wheel_wells hollows arches + paints inner liners; build_spinning_wheel rotates phases.
body = VoxelVolume(60, 28, 16)
body.box(4, 55, 2, 25, 1, 10, (220, 224, 232), material=MAT_SATIN)
before_occ = int(body.occ.sum())
carve_wheel_wells(body, axle_positions=(14, 46), side_edges=(2, 25), axis="x", radius=5.0, depth=4, z_center=2.5)
assert int(body.occ.sum()) < before_occ, "carve_wheel_wells did not carve wheel arches"
assert not body.occ[2, 2, 14] and not body.occ[2, 25, 46], "outer arch voxels should be empty"
assert body.occ[2, 6, 14] and tuple(body.rgb[2, 6, 14]) == (18, 20, 26), "inner arch liner missing"
assert body.occ[6, 14, 30], "center chassis outside wheel wells was eroded"

wheel_phases = [build_spinning_wheel(p, style="police", radius=4.0, width=4, phases=4, axis="x") for p in range(4)]
assert all(w.occ.sum() > 80 for w in wheel_phases), "wheel volume unexpectedly sparse"
assert all(w.W % 2 == 1 for w in wheel_phases), "wheel footprint should have odd diameter for symmetric rotation"
assert any(not np.array_equal(wheel_phases[0].rgb, wheel_phases[p].rgb) for p in range(1, 4)), "wheel phases do not rotate"
assert (wheel_phases[0].mat == MAT_CHROME).any() and (wheel_phases[0].mat == MAT_MATTE).any(), "wheel materials missing"
wheel_y = build_spinning_wheel(1, style="sport", radius=3.5, width=3, phases=4, axis="y")
assert wheel_y.W == 3 and wheel_y.L % 2 == 1 and wheel_y.occ.sum() > 50, "axis='y' wheel shape invalid"

# 15. strip_outline strips drawn ink outlines on bright shapes without eroding solid dark features (tires/barrels).
dark_block = view(12, 12, [(2, 2, 10, 10, (26, 28, 32))])
stripped_dark = strip_outline(dark_block, dark=70)
assert np.array_equal(stripped_dark, dark_block), "strip_outline eroded solid dark pixels with no bright interior"
bright_outlined = outlined(view(10, 10, [(0, 0, 10, 10, RED)]))
stripped_bright = strip_outline(bright_outlined, dark=70)
assert (stripped_bright[..., 0] > 180).sum() > (bright_outlined[..., 0] > 180).sum(), "strip_outline failed to strip ink border"

# Proportion alignment warning flags mismatched raw views before fit() stretches them.
bad_views = [view(20, 40, [(0, 0, 20, 40, RED)]), view(28, 18, [(0, 0, 28, 18, RED)]), view(20, 18, [(0, 0, 20, 18, RED)]), view(20, 18, [(0, 0, 20, 18, RED)])]
assert check_view_alignment(bad_views), "expected proportion-mismatch warning for 40 vs 28 length"
assert not check_view_alignment(car), f"unexpected alignment warning on matched car views: {check_view_alignment(car)}"

# 16. compute_normals handles thin 1-voxel vertical plates/fins without flattening to (0,0,+1) everywhere.
fin_vol = np.zeros((10, 12, 12, 4), np.uint8)
fin_vol[1:9, 2:10, 6] = (*DRK, 255)  # 1-voxel-thick vertical tail fin along X=6
fin_norms = compute_normals(fin_vol)
assert (fin_norms[4, 5, 6, 0] != 128) or (fin_norms[4, 5, 6, 1] != 128), "thin vertical fin normal cancelled to pure +Z"
assert fin_norms[8, 5, 6, 2] > 180, "top edge of vertical fin should still point upward"

# 17. Vectorized VoxelVolume sculpting primitives: loft, ellipsoid, tapered_limb, mirror_x, cavity AO.
hull = VoxelVolume(31, 44, 20)
hull.loft(lambda u: (3.0 + 9.0 * np.sin(u * np.pi), 2.0, 14.0), 4, 39, axis="y", col=(110, 120, 105), wall=2.0, material=MAT_SATIN)
assert not hull.occ[8, 22, 15] and hull.occ[8, 22, 4], "hollow loft filled interior or missed outer shell"
hull.ellipsoid(15, 10, 12, 4, 5, 3, (40, 60, 80), material=MAT_GLASS)
assert hull.occ[12, 10, 15] and hull.mat[12, 10, 15] == MAT_GLASS
hull.tapered_limb((4, 22, 10), (1, 30, 6), 2.4, 1.2, (80, 60, 40), bands=2, band_col=(200, 150, 60), joint_r=2.5)
hull.mirror_x(15.0, src="left")
assert hull.occ[6, 30, 29] == hull.occ[6, 30, 1], "mirror_x failed to mirror limb across X=15"
ao_before = hull.rgb.copy()
hull.compute_cavity_ao(strength=0.22)
assert hull.rgb.sum() <= ao_before.sum(), "cavity AO unexpectedly brightened voxels"

# 18. Hierarchical rig.json (parent, limits, initialAngle) + validate_rig() defect detection + clean pass.
with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    v_body = VoxelVolume(24, 30, 14)
    v_body.box(6, 18, 4, 25, 0, 11, (90, 104, 82), material=MAT_SATIN)
    v_wing = VoxelVolume(24, 30, 14)
    v_wing.box(18, 23, 12, 18, 5, 8, (76, 88, 70), material=MAT_SATIN)
    v_pod = VoxelVolume(24, 30, 14)
    v_pod.box(20, 23, 10, 19, 2, 5, (54, 58, 64), material=MAT_CHROME)
    m_body = export_part(v_body, td_p, "fuselage", pivot=(12.0, 15.0, 6.0))
    m_wing = export_part(v_wing, td_p, "wing_r", pivot=(18.0, 15.0, 7.0), axis="y", parent="fuselage", limits=(-72, 0), initial_angle=-30)
    m_pod = export_part(v_pod, td_p, "pod_r", pivot=(21.5, 15.0, 5.0), axis="x", parent="wing_r", limits=(-15, 15))
    rig_ok = write_rig_manifest(td_p, [m_body, m_wing, m_pod], (24, 30, 14))
    issues_ok = validate_rig(rig_ok)
    assert not issues_ok, f"valid hierarchical rig reported unexpected issues: {issues_ok}"

    # Verify bad rig triggers floating_pivot, missing_parent, and thin_part warnings/errors!
    bad_dir = td_p / "bad"
    m_body_bad = export_part(v_body, bad_dir, "fuselage", pivot=(12.0, 15.0, 6.0))
    v_thin = VoxelVolume(12, 12, 12)
    v_thin.box(5, 5, 5, 5, 2, 9, (180, 180, 190))
    m_bad_thin = export_part(v_thin, bad_dir, "antenna", pivot=(0.0, 0.0, 0.0), axis="z", parent="ghost_parent")
    rig_bad = write_rig_manifest(bad_dir, [m_body_bad, m_bad_thin], (24, 30, 14))
    codes = {it["code"] for it in validate_rig(rig_bad)}
    assert {"missing_parent", "floating_pivot", "thin_part"} <= codes, f"validate_rig missed defects: {codes}"

    # 19. render_rig_preview() renders crisp multi-panel sheet (rest, posed+pivots, slice-spread, exploded, 1:1 light/dark).
    prev_rig = td_p / "rig_check.png"
    render_rig_preview(rig_ok, prev_rig)
    pr_arr = np.array(Image.open(prev_rig).convert("RGB"))
    assert pr_arr.shape[0] >= 180 and pr_arr.shape[1] >= 360, f"unexpected rig preview size {pr_arr.shape}"
    dark_box = (pr_arr[..., 0] < 24) & (pr_arr[..., 1] < 24) & (pr_arr[..., 2] < 30)
    assert dark_box.sum() > 800, "missing 1:1 dark readability tile in rig_check.png"

    # 20. Upgraded rig_viewer.html embeds inverse-mapped renderer, parent-child hierarchy, limits, and slice spread.
    rig_v2 = td_p / "rig_v2.html"
    build_rig_viewer(rig_ok, rig_v2, title="Hierarchy Check")
    v2_html = rig_v2.read_text(encoding="utf-8")
    for needle in ('"parent": "wing_r"', '"limits": [-72.0, 0.0]', '"initialAngle": -30.0', 'computePartTransforms', 'drawPartInverse', 'id="spreadRange"'):
        assert needle in v2_html, f"missing {needle} in upgraded rig_viewer.html"

# 21. Zero-dependency JS animation/kinematics runtime self-check (runs when Node is available).
import shutil as _shutil
import subprocess as _subprocess
if _shutil.which("node"):
    rt_test = Path(__file__).resolve().with_name("check_runtime.mjs")
    assert rt_test.exists(), f"missing {rt_test}"
    _subprocess.run(["node", str(rt_test)], check=True)

# 22. Crisp binary-alpha pixel-art VFX strip generator + manifest + contact sheet.
with tempfile.TemporaryDirectory() as td:
    vdir = Path(td) / "vfx"
    vprev = Path(td) / "vfx_check.png"
    vman_p = export_vfx_pack(vdir, list(VFX_BUILDERS.keys()), preview_path=vprev)
    vman = _json.loads(vman_p.read_text(encoding="utf-8"))
    assert set(vman.keys()) == set(VFX_BUILDERS.keys()), f"missing VFX keys: {set(VFX_BUILDERS) - set(vman)}"
    for name, meta in vman.items():
        arr = np.array(Image.open(vdir / meta["path"]).convert("RGBA"))
        assert arr.shape == (meta["fh"], meta["frames"] * meta["fw"], 4), f"{name}: bad strip shape {arr.shape}"
        alpha_vals = set(np.unique(arr[..., 3]).tolist())
        assert alpha_vals <= {0, 255}, f"{name}: non-binary blurry alpha values {alpha_vals}"
        assert (arr[..., 3] == 255).sum() > 20, f"{name}: strip is nearly empty"
    assert vprev.exists()
    with Image.open(vprev) as vp:
        assert vp.size[0] >= 200

# 23. Single-atlas rig bundler packs multi-part strips with pixel-exact parity & viewer support.
with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    va = VoxelVolume(18, 20, 10)
    va.box(2, 15, 2, 17, 0, 8, (140, 150, 160), material=MAT_SATIN)
    vb = VoxelVolume(18, 20, 10)
    vb.box(6, 11, 6, 13, 8, 9, (250, 200, 60), emissive=True, material=MAT_CHROME)
    ma = export_part(va, td_p, "base", pivot=(9, 10, 4))
    mb = export_part(vb, td_p, "cap", pivot=(9, 10, 8), axis="z", parent="base", limits=(-90, 90))
    rp = write_rig_manifest(td_p, [ma, mb], (18, 20, 10))
    am = pack_rig_atlas(rp)
    assert (td_p / am["slices"]).exists() and (td_p / am["normals"]).exists()
    assert (td_p / am["emissive"]).exists() and (td_p / am["materials"]).exists()
    # Verify exact pixel recovery from atlas row matches individual part strip!
    atlas_arr = np.array(Image.open(td_p / am["slices"]).convert("RGBA"))
    cap_arr = np.array(Image.open(td_p / mb["slices"]).convert("RGBA"))
    row_c = am["parts"]["cap"]
    assert np.array_equal(atlas_arr[row_c["y"] : row_c["y"] + row_c["l"], : row_c["w"] * row_c["h"]], cap_arr)
    assert not validate_rig(rp), f"packed atlas rig failed validation: {validate_rig(rp)}"
    ah_p = td_p / "atlas_viewer.html"
    build_rig_viewer(rp, ah_p, title="Atlas Rig")
    ah_txt = ah_p.read_text(encoding="utf-8")
    assert '"atlas": {' in ah_txt and "decodePartVolumeFromPixels" in ah_txt and '"slicesUri"' in ah_txt

print("ok")
