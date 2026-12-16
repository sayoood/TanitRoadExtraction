"""Exact BEV grid conventions aligned with TanitMapping (`blend_v2` & SAM3 GT).

Rig frame: +x forward, +y LEFT, +z up, origin at the rear axle on the road plane.
TanitMapping `blend_v2` outputs:
  - Ahead window:  x in [0, 100) m, y in [-30, 30) m  at 0.2 m (500 x 300) or 0.1 m (1000 x 600)
  - Behind trail:  x in [-30, 0) m, y in [-30, 30) m  read from Mode-2's rolling world canvas
Combined full extraction canvas (TanitRoadExtraction canonical grid):
  - x in [-30, 100) m (130 m longitudinal), y in [-30, 30) m (60 m lateral)
  - Default extraction resolution: 0.4 m (325 x 150) for fast real-time AI & Hybrid inference,
    and 0.2 m (650 x 300) for high-precision algorithmic field analysis and visualization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CLASSES = 8
NOT_SEEN = 255
CLASS_NAMES = [
    "seen-no-class",      # 0
    "drivable",           # 1
    "lane-line",          # 2
    "crosswalk",          # 3
    "arrow-text",         # 4
    "non-drivable-edge",  # 5
    "hatched",            # 6
    "sidewalk-verge",     # 7
]
CLS_SEEN_NONE = 0
CLS_DRIVABLE = 1
CLS_LANE_LINE = 2
CLS_CROSSWALK = 3
CLS_ARROW_TEXT = 4
CLS_EDGE = 5
CLS_HATCHED = 6
CLS_SIDEWALK = 7

ROAD_SURFACE_CLASSES = (CLS_DRIVABLE, CLS_LANE_LINE, CLS_CROSSWALK, CLS_ARROW_TEXT, CLS_HATCHED)

# Exact TanitMapping RGB palette
CLASS_COLORS = np.array([
    [70, 70, 70],     # 0 seen-no-class
    [66, 114, 196],   # 1 drivable
    [255, 214, 0],    # 2 lane-line
    [0, 210, 210],    # 3 crosswalk
    [255, 60, 220],   # 4 arrow-text
    [230, 30, 30],    # 5 non-drivable-edge
    [255, 140, 0],    # 6 hatched
    [90, 200, 90],    # 7 sidewalk-verge
], dtype=np.uint8)
UNSEEN_COLOR = np.array([12, 14, 18], dtype=np.uint8)


@dataclass(frozen=True)
class RoadGrid:
    """Metric BEV raster grid in ego frame (+x forward, +y left)."""
    res: float = 0.4
    x_min: float = -28.0    # Behind ego (covered by blend_v2 trail / ego history)
    x_max: float = 100.0    # Ahead of ego (exact blend_v2 range)
    y_half: float = 30.0    # Left/right half-width (exact blend_v2 width)

    @property
    def H(self) -> int:     # rows along x (row 0 = x_min)
        return int(round((self.x_max - self.x_min) / self.res))

    @property
    def W(self) -> int:     # cols along y (col 0 = -y_half = RIGHT)
        return int(round(2.0 * self.y_half / self.res))

    def centers_xy(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.x_min + (np.arange(self.H, dtype=np.float32) + 0.5) * self.res
        ys = -self.y_half + (np.arange(self.W, dtype=np.float32) + 0.5) * self.res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        return X, Y

    def xy_to_rc(self, xy: np.ndarray) -> np.ndarray:
        """Convert ego (x, y) metres -> float (row, col) raster indices."""
        xy = np.asarray(xy, dtype=np.float64)
        r = (xy[..., 0] - self.x_min) / self.res - 0.5
        c = (xy[..., 1] + self.y_half) / self.res - 0.5
        return np.stack([r, c], axis=-1)

    def rc_to_xy(self, rc: np.ndarray) -> np.ndarray:
        """Convert float (row, col) raster indices -> ego (x, y) metres."""
        rc = np.asarray(rc, dtype=np.float64)
        x = self.x_min + (rc[..., 0] + 0.5) * self.res
        y = -self.y_half + (rc[..., 1] + 0.5) * self.res
        return np.stack([x, y], axis=-1)

    def in_bounds(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        xy = np.asarray(xy)
        return (
            (xy[..., 0] >= self.x_min + margin)
            & (xy[..., 0] <= self.x_max - margin)
            & (xy[..., 1] >= -self.y_half + margin)
            & (xy[..., 1] <= self.y_half - margin)
        )


# Standard grids: 320 x 150 at 0.4 m (clean multiple of 16/32 for FPN/ConvNeXt: 320x160 padded or 320x150)
# Using y_half = 32.0 at 0.4 m gives exact 320 x 160 (both divisible by 32!), matching TanitMapping's internal y_half=32m!
CANONICAL_GRID = RoadGrid(res=0.4, x_min=-28.0, x_max=100.0, y_half=32.0)  # 320 x 160 (exact /32!)
FINE_GRID = RoadGrid(res=0.2, x_min=-28.0, x_max=100.0, y_half=32.0)       # 640 x 320
AHEAD_GRID_02 = RoadGrid(res=0.2, x_min=0.0, x_max=100.0, y_half=30.0)     # Exact TanitMapping GT window


def colorize_probs(probs: np.ndarray, cov: np.ndarray | None = None) -> np.ndarray:
    """(8, H, W) probabilities -> driver-view RGB (H, W, 3) uint8 (forward up, left on left)."""
    cls = probs.argmax(axis=0)
    rgb = CLASS_COLORS[cls].copy()
    if cov is not None:
        unseen = cov < 0.15
        rgb[unseen] = UNSEEN_COLOR
    return np.ascontiguousarray(rgb[::-1, ::-1])


def colorize_codes(codes: np.ndarray) -> np.ndarray:
    """(H, W) uint8 codes -> driver-view RGB (H, W, 3) uint8 (forward up, left on left)."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:N_CLASSES] = CLASS_COLORS
    lut[NOT_SEEN] = UNSEEN_COLOR
    return np.ascontiguousarray(lut[codes][::-1, ::-1])


def se2_from_xyyaw(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, float(x)], [s, c, float(y)], [0.0, 0.0, 1.0]], dtype=np.float64)


def se2_inv(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    t = T[:2, 2]
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ t
    return out


def transform_points_se2(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Transform (..., 2) points by 3x3 SE(2) matrix T."""
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ T[:2, :2].T + T[:2, 2]
