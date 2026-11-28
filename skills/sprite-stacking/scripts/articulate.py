#!/usr/bin/env python3
"""Reusable voxel sculpt, material-channel, and articulated multi-part sprite-stack exporter.

Builds high-detail pixel-art objects (hardware with rounded shells/bezels, vehicles with
opening doors/hoods/interiors, consoles with hinged lids, organic foliage) as real horizontal
slice strips (`slices.png`, `normals.png`, optional `emissive.png` & `materials.png`) plus a
declarative `rig.json` hinge manifest.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from views_to_slices import compute_normals

OUT_INK = (22, 24, 30)

# Discrete material tags packed into optional `{name}_materials.png`:
#   R = id * 85 (0, 85, 170, 255), G = roughness [0..255], B = metallic [0..255], A = 255
MAT_MATTE = 0   # matte plastic, rubber, wood, stone, foliage (diffuse only)
MAT_SATIN = 1   # brushed aluminum, painted chassis, anodized metal (soft specular)
MAT_CHROME = 2  # polished stainless bezel, rims, lens rings (sharp metallic glint)
MAT_GLASS = 3   # CRT/LCD glass, windshields, lenses (sharp dielectric glint)

_MAT_LUT = np.array(
    [
        [0, 235, 0],     # MAT_MATTE
        [85, 120, 170],  # MAT_SATIN
        [170, 24, 255],  # MAT_CHROME
        [255, 16, 40],   # MAT_GLASS
    ],
    dtype=np.uint8,
)


def _hash3(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic [0, 1) uint32 spatial hash for organic pixel-art variation."""
    s_term = np.uint32((int(seed) * 1442695041) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        n = (
            x.astype(np.uint32) * np.uint32(374761393)
            + y.astype(np.uint32) * np.uint32(668265263)
            + z.astype(np.uint32) * np.uint32(2147483647)
            + s_term
        )
        n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
        n = n ^ (n >> np.uint32(16))
    return (n & np.uint32(0xFFFF)).astype(np.float32) / 65535.0


def _sdf_rrect(x: np.ndarray, y: np.ndarray, x0: float, x1: float, y0: float, y1: float, r: float) -> np.ndarray:
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    r_clamped = max(0.0, min(float(r), 0.5 * (x1 - x0), 0.5 * (y1 - y0)))
    hx = 0.5 * (x1 - x0) - r_clamped
    hy = 0.5 * (y1 - y0) - r_clamped
    qx = np.abs(x - cx) - hx
    qy = np.abs(y - cy) - hy
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_clamped


class VoxelVolume:
    """Typed 3D pixel-art canvas [H, L, W] (z up, y front = +y, x right) with emissive & material channels."""

    def __init__(self, W: int, L: int, H: int):
        self.W, self.L, self.H = int(W), int(L), int(H)
        self.occ = np.zeros((self.H, self.L, self.W), dtype=bool)
        self.rgb = np.zeros((self.H, self.L, self.W, 3), dtype=np.uint8)
        self.emi = np.zeros((self.H, self.L, self.W), dtype=bool)
        self.mat = np.zeros((self.H, self.L, self.W), dtype=np.uint8)

    def set(self, x: float, y: float, z: float, col, emissive: bool = False, material: int = MAT_MATTE):
        xi, yi, zi = int(round(x)), int(round(y)), int(round(z))
        if 0 <= xi < self.W and 0 <= yi < self.L and 0 <= zi < self.H:
            self.occ[zi, yi, xi] = True
            self.rgb[zi, yi, xi] = col
            self.emi[zi, yi, xi] = bool(emissive)
            self.mat[zi, yi, xi] = int(material) & 3

    def clear(self, x: float, y: float, z: float):
        xi, yi, zi = int(round(x)), int(round(y)), int(round(z))
        if 0 <= xi < self.W and 0 <= yi < self.L and 0 <= zi < self.H:
            self.occ[zi, yi, xi] = False
            self.emi[zi, yi, xi] = False
            self.mat[zi, yi, xi] = MAT_MATTE

    def box(
        self,
        x0,
        x1,
        y0,
        y1,
        z0,
        z1,
        col=(0, 0, 0),
        fill: bool = True,
        emissive: bool = False,
        material: int = MAT_MATTE,
    ):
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
            self.mat[za : zb + 1, ya : yb + 1, xa : xb + 1] = int(material) & 3
        else:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1] = False
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1] = False
            self.mat[za : zb + 1, ya : yb + 1, xa : xb + 1] = MAT_MATTE

    def cyl_x(
        self,
        cy,
        cz,
        r,
        x0,
        x1,
        col=(0, 0, 0),
        fill: bool = True,
        r_in: float = 0.0,
        emissive: bool = False,
        material: int = MAT_MATTE,
    ):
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
                self.mat[za : zb + 1, ya : yb + 1, x][m] = int(material) & 3
            else:
                self.occ[za : zb + 1, ya : yb + 1, x][m] = False
                self.emi[za : zb + 1, ya : yb + 1, x][m] = False
                self.mat[za : zb + 1, ya : yb + 1, x][m] = MAT_MATTE

    def cyl_y(
        self,
        cx,
        cz,
        r,
        y0,
        y1,
        col=(0, 0, 0),
        fill: bool = True,
        r_in: float = 0.0,
        emissive: bool = False,
        material: int = MAT_MATTE,
    ):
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
                self.mat[za : zb + 1, y, xa : xb + 1][m] = int(material) & 3
            else:
                self.occ[za : zb + 1, y, xa : xb + 1][m] = False
                self.emi[za : zb + 1, y, xa : xb + 1][m] = False
                self.mat[za : zb + 1, y, xa : xb + 1][m] = MAT_MATTE

    def cyl_z(
        self,
        cx,
        cy,
        r,
        z0,
        z1,
        col=(0, 0, 0),
        fill: bool = True,
        r_in: float = 0.0,
        emissive: bool = False,
        material: int = MAT_MATTE,
    ):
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
                self.mat[z, ya : yb + 1, xa : xb + 1][m] = int(material) & 3
            else:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = False
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = False
                self.mat[z, ya : yb + 1, xa : xb + 1][m] = MAT_MATTE

    def tube(self, p0, p1, r, col, emissive: bool = False, material: int = MAT_MATTE):
        a, b = np.asarray(p0, float), np.asarray(p1, float)
        steps = max(2, int(math.ceil(float(np.linalg.norm(b - a)) * 2.4)))
        for i in range(steps + 1):
            p = a + (b - a) * (i / steps)
            self.box(
                p[0] - r, p[0] + r, p[1] - r, p[1] + r, p[2] - r, p[2] + r,
                col, fill=True, emissive=emissive, material=material,
            )

    def rrect_prism(
        self,
        x0,
        x1,
        y0,
        y1,
        z0,
        z1,
        r: float,
        col=(0, 0, 0),
        *,
        fill: bool = True,
        wall: float = 0.0,
        taper_bottom: float = 0.0,
        taper_top: float = 0.0,
        bevel_z: float = 0.0,
        emissive: bool = False,
        material: int = MAT_MATTE,
    ):
        """Sculpt a rounded-rectangle prism (or hollow bezel when `wall > 0`) with optional curved
        pebble tapers (`taper_bottom`, `taper_top`) and top/bottom edge bevels (`bevel_z`).
        """
        xa = max(0, int(math.floor(min(x0, x1))))
        xb = min(self.W - 1, int(math.ceil(max(x0, x1))))
        ya = max(0, int(math.floor(min(y0, y1))))
        yb = min(self.L - 1, int(math.ceil(max(y0, y1))))
        za = max(0, int(math.floor(min(z0, z1))))
        zb = min(self.H - 1, int(math.ceil(max(z0, z1))))
        if xa > xb or ya > yb or za > zb:
            return
        yy, xx = np.mgrid[ya : yb + 1, xa : xb + 1].astype(np.float32)
        span_z = max(1.0, float(zb - za))
        for z in range(za, zb + 1):
            inset = 0.0
            if taper_bottom > 0.0:
                u = max(0.0, 1.0 - (z - za) / max(1.0, min(span_z, taper_bottom * 1.6)))
                inset += taper_bottom * (1.0 - math.sqrt(max(0.0, 1.0 - (u * 0.96) ** 2)))
            if taper_top > 0.0:
                u = max(0.0, 1.0 - (zb - z) / max(1.0, min(span_z, taper_top * 1.6)))
                inset += taper_top * (1.0 - math.sqrt(max(0.0, 1.0 - (u * 0.96) ** 2)))
            if bevel_z > 0.0:
                d_edge = min(z - za, zb - z)
                if d_edge < bevel_z:
                    inset += (bevel_z - d_edge) * 0.65
            rx0, rx1 = min(x0, x1) + inset, max(x0, x1) - inset
            ry0, ry1 = min(y0, y1) + inset, max(y0, y1) - inset
            if rx0 >= rx1 or ry0 >= ry1:
                continue
            rz = max(0.0, r - inset * 0.8)
            d = _sdf_rrect(xx, yy, rx0, rx1, ry0, ry1, rz)
            m = d <= 0.0
            if wall > 0.0:
                d_in = _sdf_rrect(xx, yy, rx0 + wall, rx1 - wall, ry0 + wall, ry1 - wall, max(0.0, rz - wall * 0.85))
                m &= d_in > 0.0
            if fill:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = True
                self.rgb[z, ya : yb + 1, xa : xb + 1][m] = col
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = bool(emissive)
                self.mat[z, ya : yb + 1, xa : xb + 1][m] = int(material) & 3
            else:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = False
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = False
                self.mat[z, ya : yb + 1, xa : xb + 1][m] = MAT_MATTE

    def foliage_tuft(
        self,
        cx: float,
        cy: float,
        cz: float,
        rx: float,
        ry: float,
        rz: float,
        col_main,
        col_hi=None,
        col_sh=None,
        *,
        seed: int = 1,
        jitter: float = 0.36,
        material: int = MAT_MATTE,
    ):
        """Sculpt an organic notched pixel-art leaf, moss, or canopy cluster (never a rigid sphere)."""
        xa = max(0, int(math.floor(cx - rx)))
        xb = min(self.W - 1, int(math.ceil(cx + rx)))
        ya = max(0, int(math.floor(cy - ry)))
        yb = min(self.L - 1, int(math.ceil(cy + ry)))
        za = max(0, int(math.floor(cz - rz)))
        zb = min(self.H - 1, int(math.ceil(cz + rz)))
        if xa > xb or ya > yb or za > zb:
            return
        if col_hi is None:
            col_hi = tuple(min(255, int(c * 1.24 + 12)) for c in col_main)
        if col_sh is None:
            col_sh = tuple(max(0, int(c * 0.68 - 6)) for c in col_main)
        zz, yy, xx = np.mgrid[za : zb + 1, ya : yb + 1, xa : xb + 1]
        dx = (xx - cx) / max(1.0, float(rx))
        dy = (yy - cy) / max(1.0, float(ry))
        dz = (zz - cz) / max(1.0, float(rz))
        j = (_hash3(xx, yy, zz, seed) - 0.5) * jitter
        m = (dx * dx + dy * dy + dz * dz + j) <= 0.92
        hi = m & (zz >= zb - 1) & (yy <= cy)
        sh = m & ~hi & ((yy > cy + ry * 0.3) | (zz < cz))
        mid = m & ~hi & ~sh

        sl_occ = self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1]
        sl_rgb = self.rgb[za : zb + 1, ya : yb + 1, xa : xb + 1]
        sl_emi = self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1]
        sl_mat = self.mat[za : zb + 1, ya : yb + 1, xa : xb + 1]
        sl_occ[m] = True
        sl_rgb[mid] = col_main
        sl_rgb[hi] = col_hi
        sl_rgb[sh] = col_sh
        sl_emi[m] = False
        sl_mat[m] = int(material) & 3

    def engrave(
        self,
        x0,
        x1,
        y0,
        y1,
        z0,
        z1,
        col,
        *,
        axis: str = "x",
        step: int = 3,
        width: int = 1,
        material: int | None = None,
    ):
        """Paint repeating vents, speaker grilles, or etched lines onto occupied voxels in a region."""
        xa = max(0, int(math.floor(min(x0, x1))))
        xb = min(self.W - 1, int(math.ceil(max(x0, x1))))
        ya = max(0, int(math.floor(min(y0, y1))))
        yb = min(self.L - 1, int(math.ceil(max(y0, y1))))
        za = max(0, int(math.floor(min(z0, z1))))
        zb = min(self.H - 1, int(math.ceil(max(z0, z1))))
        if xa > xb or ya > yb or za > zb:
            return
        step = max(1, int(step))
        width = max(1, int(width))
        zz, yy, xx = np.mgrid[za : zb + 1, ya : yb + 1, xa : xb + 1]
        if axis == "x":
            stripe = ((xx - xa) % step) < width
        elif axis == "y":
            stripe = ((yy - ya) % step) < width
        else:
            stripe = ((zz - za) % step) < width
        sl_occ = self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1]
        m = sl_occ & stripe
        self.rgb[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = col
        if material is not None:
            self.mat[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = int(material) & 3

    def apply_patina(
        self,
        col,
        *,
        x0=None,
        x1=None,
        y0=None,
        y1=None,
        z0=None,
        z1=None,
        scale: float = 0.14,
        threshold: float = 0.64,
        seed: int = 1,
        material: int | None = None,
    ):
        """Apply smooth organic weathering/patina patches onto occupied voxels (zero boxy noise)."""
        xa = 0 if x0 is None else max(0, int(math.floor(x0)))
        xb = self.W - 1 if x1 is None else min(self.W - 1, int(math.ceil(x1)))
        ya = 0 if y0 is None else max(0, int(math.floor(y0)))
        yb = self.L - 1 if y1 is None else min(self.L - 1, int(math.ceil(y1)))
        za = 0 if z0 is None else max(0, int(math.floor(z0)))
        zb = self.H - 1 if z1 is None else min(self.H - 1, int(math.ceil(z1)))
        if xa > xb or ya > yb or za > zb:
            return
        zz, yy, xx = np.mgrid[za : zb + 1, ya : yb + 1, xa : xb + 1].astype(np.float32)
        ph = float(seed) * 1.37
        field = (
            np.sin(xx * scale + yy * scale * 0.55 + ph) * 0.38
            + np.sin(xx * scale * 0.45 - yy * scale * 0.82 + zz * scale * 0.6 + ph * 1.7) * 0.34
            + np.cos(xx * scale * 1.65 + yy * scale * 1.35 - zz * scale * 0.9 - ph) * 0.28
        ) * 0.5 + 0.5
        sl_occ = self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1]
        m = sl_occ & (field >= threshold)
        self.rgb[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = col
        if material is not None:
            self.mat[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = int(material) & 3

    def bevel_edges(self, passes: int = 1):
        """Trim sharp exposed outer box corners into crisp pixel chamfers without eroding thin parts."""
        for _ in range(max(1, int(passes))):
            occ = self.occ
            p = np.pad(occ, 1, mode="constant", constant_values=False)
            nx = p[1:-1, 1:-1, :-2].astype(np.uint8) + p[1:-1, 1:-1, 2:].astype(np.uint8)
            ny = p[1:-1, :-2, 1:-1].astype(np.uint8) + p[1:-1, 2:, 1:-1].astype(np.uint8)
            nz = p[:-2, 1:-1, 1:-1].astype(np.uint8) + p[2:, 1:-1, 1:-1].astype(np.uint8)
            # Only trim true 3-axis outer corners (one neighbor on each of x, y, z -> total 3)
            # so flat faces, edges, and thin 2px posts stay completely intact.
            corner = occ & (nx == 1) & (ny == 1) & (nz == 1)
            self.occ[corner] = False
            self.emi[corner] = False
            self.mat[corner] = MAT_MATTE

    def shade_surface(self, warm_top: float = 1.14, cool_shadow: float = 0.76, z_ao_min: float = 0.85):
        """Apply crisp 3-tone hue-shifted directional shading while respecting emissive & chrome/glass."""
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
        gloss = (self.mat == MAT_CHROME) | (self.mat == MAT_GLASS)
        m_top = occ & top_open
        top_boost = np.where(gloss[m_top], warm_top + 0.08, warm_top)
        rgb[m_top, 0] = np.clip(rgb[m_top, 0] * top_boost + 9, 0, 255)
        rgb[m_top, 1] = np.clip(rgb[m_top, 1] * (top_boost - 0.02) + 7, 0, 255)
        rgb[m_top, 2] = np.clip(rgb[m_top, 2] * (top_boost - 0.07) + 3, 0, 255)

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

    def to_material_volume(self) -> np.ndarray:
        vol = np.zeros((self.H, self.L, self.W, 4), dtype=np.uint8)
        vol[self.occ, :3] = _MAT_LUT[self.mat[self.occ]]
        vol[self.occ, 3] = 255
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
    export_materials: bool = True,
) -> dict:
    """Trim a part to its tight occupied box and save slices.png (+ normals, emissive, materials)."""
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
        "pivot": [
            float(p)
            for p in (
                pivot
                if pivot is not None
                else (origin[0] + (x0 + x1) * 0.5, origin[1] + (y0 + y1) * 0.5, origin[2] + z0)
            )
        ],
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
    if export_materials and (vol.occ & (vol.mat != MAT_MATTE)).any():
        mat = vol.to_material_volume()[z0:z1, y0:y1, x0:x1]
        mstrip = np.concatenate(list(mat), axis=1)
        mp_path = out_dir / f"{name}_materials.png"
        Image.fromarray(mstrip).save(mp_path)
        meta["materials"] = mp_path.name
    return meta


def export_decal(
    image: np.ndarray | Image.Image | Path | str,
    out_dir: Path,
    name: str,
    *,
    origin: tuple[float, float, float],
    u_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    v_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    emissive: bool = False,
    thickness: int = 0,
    edge_color: tuple[int, int, int] = (140, 140, 148),
    part: str | None = None,
) -> dict:
    """Save a crisp 2D pixel-art decal/screen PNG and return its 3D plane placement for `rig.json`.

    The decal renders via exact inverse-affine projection into the shared 3D depth buffer so fine
    text, screens, watch dials, and logos stay pixel-sharp at every 3D tilt angle with zero holes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(image, (str, Path)):
        im = Image.open(image).convert("RGBA")
    elif isinstance(image, Image.Image):
        im = image.convert("RGBA")
    else:
        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=2)
        im = Image.fromarray(arr).convert("RGBA")

    decal_path = out_dir / f"{name}_decal.png"
    im.save(decal_path)
    return {
        "name": name,
        "w": int(im.width),
        "h": int(im.height),
        "origin": [float(c) for c in origin],
        "uAxis": [float(c) for c in u_axis],
        "vAxis": [float(c) for c in v_axis],
        "emissive": bool(emissive),
        "thickness": int(max(0, thickness)),
        "edgeColor": [int(c) for c in edge_color],
        "part": part,
        "image": decal_path.name,
    }


def write_rig_manifest(
    out_dir: Path,
    parts_meta: list[dict],
    bounds: tuple[int, int, int],
    decals: list[dict] | None = None,
) -> Path:
    manifest: dict = {
        "version": 1,
        "bounds": {"w": int(bounds[0]), "l": int(bounds[1]), "h": int(bounds[2])},
        "center": [(bounds[0] - 1) * 0.5, (bounds[1] - 1) * 0.5, 0.0],
        "parts": parts_meta,
    }
    if decals:
        manifest["decals"] = decals
    out = Path(out_dir) / "rig.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def _file_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_rig_viewer(rig_path: Path, out_path: Path, title: str | None = None) -> Path:
    """Embed a multi-part `rig.json` (plus optional crisp 3D decals) into a self-contained HTML viewer."""
    rig_path = Path(rig_path)
    out_path = Path(out_path)
    rig_dir = rig_path.parent
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    template_path = Path(__file__).with_name("rig_viewer.html")
    html = template_path.read_text(encoding="utf-8")

    embedded_parts = []
    for p in rig["parts"]:
        ep = {
            "name": p["name"],
            "w": int(p["w"]),
            "l": int(p["l"]),
            "h": int(p["h"]),
            "offset": p["offset"],
            "pivot": p["pivot"],
            "axis": p.get("axis"),
            "voxels": int(p.get("voxels", 0)),
            "slicesUri": _file_data_uri(rig_dir / p["slices"]),
        }
        if p.get("normals") and (rig_dir / p["normals"]).exists():
            ep["normalsUri"] = _file_data_uri(rig_dir / p["normals"])
        if p.get("emissive") and (rig_dir / p["emissive"]).exists():
            ep["emissiveUri"] = _file_data_uri(rig_dir / p["emissive"])
        if p.get("materials") and (rig_dir / p["materials"]).exists():
            ep["materialsUri"] = _file_data_uri(rig_dir / p["materials"])
        embedded_parts.append(ep)

    embedded_decals = []
    for d in rig.get("decals", []):
        img_p = rig_dir / d["image"]
        if not img_p.exists():
            continue
        embedded_decals.append({
            **{k: v for k, v in d.items() if k != "image"},
            "imageUri": _file_data_uri(img_p),
        })

    payload = {
        "title": title or rig_dir.parent.name or rig_dir.name,
        "bounds": rig["bounds"],
        "center": rig["center"],
        "parts": embedded_parts,
        "decals": embedded_decals,
    }
    marker = "/*__EMBEDDED_RIG__*/null"
    if marker not in html:
        raise RuntimeError(f"Template marker not found in {template_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html.replace(marker, json.dumps(payload), 1), encoding="utf-8")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build a standalone 3D HTML viewer from an articulated rig.json.")
    p.add_argument("rig", type=Path, help="Path to rig.json exported by write_rig_manifest()")
    p.add_argument("--html", type=Path, required=True, help="Output self-contained interactive 3D HTML viewer")
    p.add_argument("--title", type=str, default=None, help="Optional viewer header title")
    a = p.parse_args()
    out = build_rig_viewer(a.rig, a.html, title=a.title)
    print(f"3D rig viewer -> {out}")


if __name__ == "__main__":
    main()
