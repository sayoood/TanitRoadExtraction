"""Inference bridge connecting TanitMapping's top-ranked `blend_v2` maps + ego motion to TanitRoadExtraction.

Strict inference contract (per project requirement):
  At inference time, TanitRoadExtraction consumes ONLY:
    1. TanitMapping BEV semantic maps (8-class probabilities or logits + observability coverage)
       produced by the top-ranked model `Sayood/tanitmapping-blend-v2` (wide+tele, mIoU 0.297, ECE 0.016).
    2. Ego motion data: planar SE(2) pose T_world_ego(t) (or incremental delta T_{t-1->t}),
       velocity v(t), yaw rate omega(t), and timestamp t.
  Zero raw camera images enter TanitRoadExtraction!

This module maintains a rolling ego-motion-stabilized world canvas (mirroring TanitMapping Mode 3's
calibrated log-linear pooling) so every extraction step sees the full [-28, 100] m x [-32, 32] m
corridor (both ahead and behind the vehicle) plus the ego-motion trajectory buffer.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .grid import CANONICAL_GRID, N_CLASSES, NOT_SEEN, RoadGrid, se2_inv, transform_points_se2


@dataclass
class TanitMapFrame:
    """Single inference input packet: TanitMapping map + ego motion ONLY."""
    probs: np.ndarray              # (8, H, W) calibrated probabilities on `grid`
    coverage: np.ndarray           # (H, W) observability in [0, 1]
    grid: RoadGrid                 # Spatial grid of `probs`
    T_world_ego: np.ndarray        # (3, 3) SE(2) pose world <- ego
    timestamp_s: float
    velocity_mps: float
    yaw_rate_rps: float
    ego_history_xy: np.ndarray     # (K, 2) recent ego positions in CURRENT ego frame
    source_model: str = "Sayood/tanitmapping-blend-v2"


class EgoStabilizedTanitBuffer:
    """Rolling world-frame canvas fusing streaming TanitMapping `blend_v2` maps using ONLY ego motion."""

    def __init__(
        self,
        out_grid: RoadGrid = CANONICAL_GRID,
        canvas_size_m: float = 240.0,
        range_tau_m: float = 18.0,
        history_len: int = 80,
    ):
        self.out_grid = out_grid
        self.res = out_grid.res
        self.S = int(round(canvas_size_m / self.res))
        self.range_tau = range_tau_m
        self.A = np.zeros((N_CLASSES, self.S, self.S), dtype=np.float32)
        self.W = np.zeros((self.S, self.S), dtype=np.float32)
        self.origin: np.ndarray | None = None
        self.pose_history: deque[tuple[float, np.ndarray]] = deque(maxlen=history_len)
        self._out_X, self._out_Y = out_grid.centers_xy()
        self._out_xy = np.stack([self._out_X, self._out_Y], axis=-1)

    def reset(self) -> None:
        self.A.fill(0.0)
        self.W.fill(0.0)
        self.origin = None
        self.pose_history.clear()

    def _ensure_origin(self, T_world_ego: np.ndarray) -> None:
        center_w = T_world_ego[:2, :2] @ np.array([35.0, 0.0]) + T_world_ego[:2, 2]
        half = 0.5 * self.S * self.res
        if self.origin is None:
            self.origin = np.floor((center_w - half) / self.res) * self.res
            return
        # Re-center by integer cell shifts when ego window approaches canvas border
        margin = 75.0
        if (
            center_w[0] - self.origin[0] < margin
            or self.origin[0] + self.S * self.res - center_w[0] < margin
            or center_w[1] - self.origin[1] < margin
            or self.origin[1] + self.S * self.res - center_w[1] < margin
        ):
            new_origin = np.floor((center_w - half) / self.res) * self.res
            shift = np.round((new_origin - self.origin) / self.res).astype(int)
            sx, sy = int(shift[0]), int(shift[1])
            self.A = _shift_3d(self.A, -sy, -sx)
            self.W = _shift_2d(self.W, -sy, -sx)
            self.origin = self.origin + shift * self.res

    def update(
        self,
        probs_in: np.ndarray,
        grid_in: RoadGrid,
        T_world_ego: np.ndarray,
        timestamp_s: float,
        cov_in: np.ndarray | None = None,
    ) -> TanitMapFrame:
        """Fuse one incoming TanitMapping `blend_v2` frame with ego pose T_world_ego."""
        T = np.asarray(T_world_ego, dtype=np.float64)
        if T.shape == (4, 4):
            yaw = float(np.arctan2(T[1, 0], T[0, 0]))
            c, s = np.cos(yaw), np.sin(yaw)
            T = np.array([[c, -s, T[0, 3]], [s, c, T[1, 3]], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Estimate velocity & yaw rate purely from ego motion poses
        vel, yaw_rate = 0.0, 0.0
        if len(self.pose_history) > 0:
            t_prev, T_prev = self.pose_history[-1]
            dt = max(timestamp_s - t_prev, 1e-3)
            dT = se2_inv(T_prev) @ T
            vel = float(np.hypot(dT[0, 2], dT[1, 2]) / dt)
            yaw_rate = float(np.arctan2(dT[1, 0], dT[0, 0]) / dt)
        self.pose_history.append((timestamp_s, T.copy()))

        self._ensure_origin(T)

        # Splat incoming frame into world canvas via calibrated log-linear pooling
        p = np.clip(np.asarray(probs_in, dtype=np.float32), 1e-4, 1.0)
        p = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-6)
        cov = np.ones(p.shape[1:], dtype=np.float32) if cov_in is None else np.clip(cov_in.astype(np.float32), 0.0, 1.0)

        X_in, Y_in = grid_in.centers_xy()
        conf = p.max(axis=0)
        rel = np.exp(-np.maximum(X_in, 0.0) / self.range_tau).astype(np.float32)
        w_in = rel * (conf ** 2) * np.clip(cov, 0.05, 1.0)
        log_p = np.log(p)

        # Compute bounding box of input window in canvas coordinates (row=world y, col=world x)
        corners_ego = np.array([
            [grid_in.x_min, -grid_in.y_half],
            [grid_in.x_min, grid_in.y_half],
            [grid_in.x_max, -grid_in.y_half],
            [grid_in.x_max, grid_in.y_half],
        ])
        corners_w = transform_points_se2(corners_ego, T)
        cx0 = max(0, int(np.floor((corners_w[:, 0].min() - self.origin[0]) / self.res)))
        cx1 = min(self.S, int(np.ceil((corners_w[:, 0].max() - self.origin[0]) / self.res)) + 1)
        cy0 = max(0, int(np.floor((corners_w[:, 1].min() - self.origin[1]) / self.res)))
        cy1 = min(self.S, int(np.ceil((corners_w[:, 1].max() - self.origin[1]) / self.res)) + 1)

        if cx1 > cx0 and cy1 > cy0:
            xs = self.origin[0] + (np.arange(cx0, cx1) + 0.5) * self.res
            ys = self.origin[1] + (np.arange(cy0, cy1) + 0.5) * self.res
            WX, WY = np.meshgrid(xs, ys, indexing="xy")  # (ny, nx)
            Tinv = se2_inv(T)
            pts_ego = transform_points_se2(np.stack([WX, WY], axis=-1), Tinv)
            rc = grid_in.xy_to_rc(pts_ego)
            inside = (
                (rc[..., 0] >= 0)
                & (rc[..., 0] <= grid_in.H - 1)
                & (rc[..., 1] >= 0)
                & (rc[..., 1] <= grid_in.W - 1)
            )
            coords = np.vstack([rc[..., 0].ravel(), rc[..., 1].ravel()])
            ws = map_coordinates(w_in, coords, order=1, mode="constant", cval=0.0).reshape(WX.shape) * inside
            for c in range(N_CLASSES):
                lp_c = map_coordinates(log_p[c], coords, order=1, mode="constant", cval=0.0).reshape(WX.shape)
                self.A[c, cy0:cy1, cx0:cx1] += lp_c * ws
            self.W[cy0:cy1, cx0:cx1] += ws

        # Read out canonical ego window [-28, 100] m x [-32, 32] m
        w_pts = transform_points_se2(self._out_xy, T)
        gx = (w_pts[..., 0] - self.origin[0]) / self.res - 0.5
        gy = (w_pts[..., 1] - self.origin[1]) / self.res - 0.5
        coords_out = np.vstack([gy.ravel(), gx.ravel()])
        W_out = map_coordinates(self.W, coords_out, order=1, mode="constant", cval=0.0).reshape(
            self.out_grid.H, self.out_grid.W
        )
        A_out = np.zeros((N_CLASSES, self.out_grid.H, self.out_grid.W), dtype=np.float32)
        for c in range(N_CLASSES):
            A_out[c] = map_coordinates(self.A[c], coords_out, order=1, mode="constant", cval=0.0).reshape(
                self.out_grid.H, self.out_grid.W
            )

        eps = 1e-4
        logits = A_out / np.maximum(W_out[None, :, :], eps)
        logits -= logits.max(axis=0, keepdims=True)
        ex = np.exp(np.clip(logits, -30.0, 0.0))
        probs_out = ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-6)
        cov_out = np.clip(1.0 - np.exp(-W_out * 6.0), 0.0, 1.0).astype(np.float32)

        # Ego history transformed into current ego frame
        Tinv = se2_inv(T)
        hist_w = np.array([p_h[:2, 2] for _, p_h in self.pose_history], dtype=np.float64)
        hist_ego = transform_points_se2(hist_w, Tinv)

        return TanitMapFrame(
            probs=probs_out.astype(np.float32),
            coverage=cov_out,
            grid=self.out_grid,
            T_world_ego=T,
            timestamp_s=timestamp_s,
            velocity_mps=vel,
            yaw_rate_rps=yaw_rate,
            ego_history_xy=hist_ego,
        )


def codes_to_soft_probs(codes: np.ndarray, confidence: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Convert uint8 TanitMapping/SAM3 class codes (H, W) into calibrated (8, H, W) probabilities + coverage."""
    H, W = codes.shape
    seen = codes != NOT_SEEN
    probs = np.full((N_CLASSES, H, W), (1.0 - confidence) / max(N_CLASSES - 1, 1), dtype=np.float32)
    valid_codes = np.where(seen, np.clip(codes, 0, N_CLASSES - 1), 0)
    rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    probs[valid_codes, rows, cols] = confidence
    # Unseen cells carry uniform uncertainty
    probs[:, ~seen] = 1.0 / N_CLASSES
    return probs, seen.astype(np.float32)


def _shift_2d(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    H, W = x.shape
    out = np.zeros_like(x)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if abs(dy) < H and abs(dx) < W:
        out[yd, xd] = x[ys, xs]
    return out


def _shift_3d(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    C, H, W = x.shape
    out = np.zeros_like(x)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if abs(dy) < H and abs(dx) < W:
        out[:, yd, xd] = x[:, ys, xs]
    return out
