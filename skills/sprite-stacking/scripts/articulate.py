#!/usr/bin/env python3
"""Reusable voxel sculpt, hollowing, and articulated multi-part sprite-stack exporter.

Builds ultra-detailed pixel-art objects (vehicles with opening doors/hoods/interiors,
mechs with articulated joints, cutaway machines) as real horizontal slice strips (`slices.png`,
optional `normals.png` and `emissive.png`) plus a declarative `rig.json` hinge manifest.
Every part also projects a 4-view sheet (`views.png`) compatible with `views_to_slices.py`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from views_to_slices import compute_normals

OUT_INK = (22, 24, 30)


class VoxelVolume:
    """Typed 3D pixel-art canvas [H, L, W] (z up, y front = +y, x right) with emissive channel."""

    def __init__(self, W: int, L: int, H: int):
        self.W, self.L, self.H = int(W), int(L), int(H)
        self.occ = np.zeros((self.H, self.L, self.W), dtype=bool)
        self.rgb = np.zeros((self.H, self.L, self.W, 3), dtype=np.uint8)
        self.emi = np.zeros((self.H, self.L, self.W), dtype=bool)

    def set(self, x: float, y: float, z: float, col, emissive: bool = False):
        xi, yi, zi = int(round(x)), int(round(y)), int(round(z))
        if 0 <= xi < self.W and 0 <= yi < self.L and 0 <= zi < self.H:
            self.occ[zi, yi, xi] = True
            self.rgb[zi, yi, xi] = col
            self.emi[zi, yi, xi] = bool(emissive)

    def clear(self, x: float, y: float, z: float):
        xi, yi, zi = int(round(x)), int(round(y)), int(round(z))
        if 0 <= xi < self.W and 0 <= yi < self.L and 0 <= zi < self.H:
            self.occ[zi, yi, xi] = False
            self.emi[zi, yi, xi] = False

    def box(self, x0, x1, y0, y1, z0, z1, col=(0, 0, 0), fill: bool = True, emissive: bool = False):
        xa = max(0, int(math.floor(min(x0, x1))))
        xb = min(self.W - 1, int(math.ceil(max(x0, x1))))
        ya = max(0, int(math.floor(min(y0, y1))))
        yb = min(self.L - 1, int(math.ceil(max(y0, y1))))
        za = max(0, int(math.floor(min(z0, z1))))
        zb = min(self.H - 1, int(math.ceil(max(z0, z1))))
        if xa > xb or ya > yb or za > zb:
            return
        if fill:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1] = True
            self.rgb[za : zb + 1, ya : yb + 1, xa : xb + 1] = col
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1] = bool(emissive)
        else:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1] = False
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1] = False

    def cyl_x(self, cy, cz, r, x0, x1, col=(0, 0, 0), fill: bool = True, r_in: float = 0.0, emissive: bool = False):
        xa = max(0, int(math.floor(min(x0, x1))))
        xb = min(self.W - 1, int(math.ceil(max(x0, x1))))
        ya = max(0, int(math.floor(cy - r)))
        yb = min(self.L - 1, int(math.ceil(cy + r)))
        za = max(0, int(math.floor(cz - r)))
        zb = min(self.H - 1, int(math.ceil(cz + r)))
        if xa > xb or ya > yb or za > zb:
            return
        zz, yy = np.mgrid[za : zb + 1, ya : yb + 1]
        d2 = (yy - cy) ** 2 + (zz - cz) ** 2
        m = (d2 <= r * r) & (d2 >= r_in * r_in)
        for x in range(xa, xb + 1):
            if fill:
                self.occ[za : zb + 1, ya : yb + 1, x][m] = True
                self.rgb[za : zb + 1, ya : yb + 1, x][m] = col
                self.emi[za : zb + 1, ya : yb + 1, x][m] = bool(emissive)
            else:
                self.occ[za : zb + 1, ya : yb + 1, x][m] = False
                self.emi[za : zb + 1, ya : yb + 1, x][m] = False

    def cyl_y(self, cx, cz, r, y0, y1, col=(0, 0, 0), fill: bool = True, r_in: float = 0.0, emissive: bool = False):
        ya = max(0, int(math.floor(min(y0, y1))))
        yb = min(self.L - 1, int(math.ceil(max(y0, y1))))
        xa = max(0, int(math.floor(cx - r)))
        xb = min(self.W - 1, int(math.ceil(cx + r)))
        za = max(0, int(math.floor(cz - r)))
        zb = min(self.H - 1, int(math.ceil(cz + r)))
        if xa > xb or ya > yb or za > zb:
            return
        zz, xx = np.mgrid[za : zb + 1, xa : xb + 1]
        d2 = (xx - cx) ** 2 + (zz - cz) ** 2
        m = (d2 <= r * r) & (d2 >= r_in * r_in)
        for y in range(ya, yb + 1):
            if fill:
                self.occ[za : zb + 1, y, xa : xb + 1][m] = True
                self.rgb[za : zb + 1, y, xa : xb + 1][m] = col
                self.emi[za : zb + 1, y, xa : xb + 1][m] = bool(emissive)
            else:
                self.occ[za : zb + 1, y, xa : xb + 1][m] = False
                self.emi[za : zb + 1, y, xa : xb + 1][m] = False

    def cyl_z(self, cx, cy, r, z0, z1, col=(0, 0, 0), fill: bool = True, r_in: float = 0.0, emissive: bool = False):
        za = max(0, int(math.floor(min(z0, z1))))
        zb = min(self.H - 1, int(math.ceil(max(z0, z1))))
        xa = max(0, int(math.floor(cx - r)))
        xb = min(self.W - 1, int(math.ceil(cx + r)))
        ya = max(0, int(math.floor(cy - r)))
        yb = min(self.L - 1, int(math.ceil(cy + r)))
        if xa > xb or ya > yb or za > zb:
            return
        yy, xx = np.mgrid[ya : yb + 1, xa : xb + 1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        m = (d2 <= r * r) & (d2 >= r_in * r_in)
        for z in range(za, zb + 1):
            if fill:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = True
                self.rgb[z, ya : yb + 1, xa : xb + 1][m] = col
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = bool(emissive)
            else:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = False
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = False

    def tube(self, p0, p1, r, col, emissive: bool = False):
        a, b = np.asarray(p0, float), np.asarray(p1, float)
        steps = max(2, int(math.ceil(float(np.linalg.norm(b - a)) * 2.4)))
        for i in range(steps + 1):
            p = a + (b - a) * (i / steps)
            self.box(p[0] - r, p[0] + r, p[1] - r, p[1] + r, p[2] - r, p[2] + r, col, fill=True, emissive=emissive)

    def shade_surface(self, warm_top: float = 1.14, cool_shadow: float = 0.76, z_ao_min: float = 0.85):
        """Apply crisp 3-tone hue-shifted directional shading while preserving emissive pixels."""
        occ = self.occ & ~self.emi
        H, L, W = self.H, self.L, self.W
        top_open = np.zeros_like(self.occ)
        top_open[-1] = True
        top_open[:-1] = ~self.occ[1:]
        left_open = np.zeros_like(self.occ)
        left_open[:, :, 0] = True
        left_open[:, :, 1:] = ~self.occ[:, :, :-1]
        right_open = np.zeros_like(self.occ)
        right_open[:, :, -1] = True
        right_open[:, :, :-1] = ~self.occ[:, :, 1:]
        bot_open = np.zeros_like(self.occ)
        bot_open[0] = True
        bot_open[1:] = ~self.occ[:-1]

        rgb = self.rgb.astype(np.float32)
        m_top = occ & top_open
        rgb[m_top, 0] = np.clip(rgb[m_top, 0] * warm_top + 9, 0, 255)
        rgb[m_top, 1] = np.clip(rgb[m_top, 1] * (warm_top - 0.02) + 7, 0, 255)
        rgb[m_top, 2] = np.clip(rgb[m_top, 2] * (warm_top - 0.07) + 3, 0, 255)

        m_sh = occ & ~top_open & (right_open | bot_open) & ~left_open
        rgb[m_sh, 0] = np.clip(rgb[m_sh, 0] * cool_shadow - 4, 0, 255)
        rgb[m_sh, 1] = np.clip(rgb[m_sh, 1] * (cool_shadow + 0.03) - 3, 0, 255)
        rgb[m_sh, 2] = np.clip(rgb[m_sh, 2] * (cool_shadow + 0.11) + 2, 0, 255)

        m_left = occ & ~top_open & left_open & ~right_open
        rgb[m_left, 0] = np.clip(rgb[m_left, 0] * 1.05 + 3, 0, 255)
        rgb[m_left, 1] = np.clip(rgb[m_left, 1] * 1.04 + 2, 0, 255)

        z_ao = np.linspace(z_ao_min, 1.02, H, dtype=np.float32)[:, None, None]
        rgb[occ] = np.clip(rgb[occ] * z_ao.repeat(L, axis=1).repeat(W, axis=2)[occ, None], 0, 255)
        self.rgb = rgb.astype(np.uint8)

    def to_rgba_volume(self) -> np.ndarray:
        vol = np.zeros((self.H, self.L, self.W, 4), dtype=np.uint8)
        vol[self.occ, :3] = self.rgb[self.occ]
        vol[self.occ, 3] = 255
        return vol

    def to_emissive_volume(self) -> np.ndarray:
        vol = np.zeros((self.H, self.L, self.W, 4), dtype=np.uint8)
        m = self.occ & self.emi
        vol[m, :3] = self.rgb[m]
        vol[m, 3] = 255
        return vol


def export_part(
    vol: VoxelVolume,
    out_dir: Path,
    name: str,
    *,
    pivot: tuple[float, float, float] | None = None,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: str | None = None,
    export_normals: bool = True,
    export_emissive: bool = True,
) -> dict:
    """Trim a part to its tight occupied box and save slices.png (+ normals.png, emissive.png)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zs, ys, xs = np.nonzero(vol.occ)
    if len(zs) == 0:
        raise ValueError(f"Part '{name}' is empty")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    z0, z1 = int(zs.min()), int(zs.max()) + 1

    rgba = vol.to_rgba_volume()[z0:z1, y0:y1, x0:x1]
    strip = np.concatenate(list(rgba), axis=1)
    slices_path = out_dir / f"{name}_slices.png"
    Image.fromarray(strip).save(slices_path)

    meta = {
        "name": name,
        "w": int(x1 - x0),
        "l": int(y1 - y0),
        "h": int(z1 - z0),
        "offset": [float(origin[0] + x0), float(origin[1] + y0), float(origin[2] + z0)],
        "pivot": [float(p) for p in (pivot if pivot is not None else (origin[0] + (x0 + x1) * 0.5, origin[1] + (y0 + y1) * 0.5, origin[2] + z0))],
        "axis": axis,
        "slices": slices_path.name,
        "voxels": int(vol.occ.sum()),
    }
    if export_normals:
        nstrip = np.concatenate(list(compute_normals(rgba)), axis=1)
        np_path = out_dir / f"{name}_normals.png"
        Image.fromarray(nstrip).save(np_path)
        meta["normals"] = np_path.name
    if export_emissive and (vol.occ & vol.emi).any():
        emi = vol.to_emissive_volume()[z0:z1, y0:y1, x0:x1]
        estrip = np.concatenate(list(emi), axis=1)
        ep_path = out_dir / f"{name}_emissive.png"
        Image.fromarray(estrip).save(ep_path)
        meta["emissive"] = ep_path.name
    return meta


def write_rig_manifest(out_dir: Path, parts_meta: list[dict], bounds: tuple[int, int, int]) -> Path:
    manifest = {
        "version": 1,
        "bounds": {"w": int(bounds[0]), "l": int(bounds[1]), "h": int(bounds[2])},
        "center": [(bounds[0] - 1) * 0.5, (bounds[1] - 1) * 0.5, 0.0],
        "parts": parts_meta,
    }
    out = Path(out_dir) / "rig.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out
