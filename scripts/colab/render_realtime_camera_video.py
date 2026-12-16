"""Real-Time End-to-End 3-Panel Cinema Video Renderer on Google Colab GPU.

Runs BOTH neural stacks LIVE frame-by-frame at true 10 Hz real time (1920 x 1080, 10 fps):
  1. Left-Top   : Real front-wide camera image (`camera_front_wide_120fov`) with clean calibrated
                  f-theta AR ribbon of the Top-1 MAP (`H0`) ego trajectory (Comfort & Racing).
  2. Left-Bottom: Live Multi-Hypothesis Gibbs Posterior (`H0 Hybrid MAP`, `H1 AI Imagination`,
                  `H2 Algo Geometric`), live Environment confidence bars, topological invariants
                  (Betti b0/b1, Euler chi, Artin braid B_N), and 5-mode trajectory telemetry.
  3. Center     : Real-time TanitMap (`Sayood/tanitmapping-blend-v2`) live BEV semantic map
                  inferred from the real camera + ego-motion behind-the-car memory (-28..+100 m).
  4. Right      : Real-time extracted roads (`TanitHybrid-STRF`, consuming strictly the live
                  blend_v2 BEV map + ego motion — ZERO cameras!) visualizing the MOST PLAUSIBLE
                  hypotheses: clean plausibility-gated, NMS-deduplicated H0 MAP C2 splines,
                  outer D-brane curbs, certified S1 rings, directed nav links, trajectories,
                  and subtle H1/H2 alternative hypothesis envelopes where the road is ambiguous.

NOTE ON DATA LICENSING:
  Output MP4s contain real NVIDIA PhysicalAI-Autonomous-Vehicles front-camera frames and are
  written to `media_raw/` (git-ignored) for local/internal review only — never push raw PAI-AV
  camera footage to public repositories.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/content/tanit_roadext")
sys.path.insert(0, str(WORK / "repo"))
sys.path.insert(0, str(WORK / "tanitmap_repo"))

os.environ.setdefault("TANITMAP_ROOT", str(WORK / "tanitmap_work"))

from tanitroad.ai.inference import TanitAIExtractor
from tanitroad.ai.model import StringFormerConfig, TanitStringFormer
from tanitroad.algo.extractor import TanitAlgoExtractor
from tanitroad.hybrid.extractor import TanitHybridExtractor
from tanitroad.math_strf.polyakov_action import sample_field
from tanitroad.schema import NavLinkKind, RoadString, StringKind
from tanitroad.tanit_bridge.blend_v2_adapter import EgoStabilizedTanitBuffer, TanitMapFrame
from tanitroad.tanit_bridge.grid import CANONICAL_GRID, ROAD_SURFACE_CLASSES, RoadGrid

TANIT_BLEND_V2_GRID = RoadGrid(res=0.2, x_min=0.0, x_max=100.0, y_half=30.0)

# ------------------------------------------------------------------ Dark Automotive HUD Palette (RGB)
W_OUT, H_OUT, FPS = 1920, 1080, 10
BG = (11, 14, 20)
PANEL = (18, 23, 34)
CARD = (22, 29, 43)
BORDER = (44, 56, 78)
FG = (238, 242, 248)
MUTED = (146, 160, 184)
CYAN = (0, 229, 255)
MAG = (255, 110, 247)
GOLD = (255, 209, 102)
GREEN = (104, 240, 156)
RED = (255, 77, 90)
BLUE = (79, 140, 255)

CLASS_RGB = np.array([
    [18, 22, 30],     # 0 seen-no-class
    [48, 86, 148],    # 1 drivable
    [255, 214, 64],   # 2 lane-line
    [235, 242, 250],  # 3 crosswalk
    [0, 230, 240],    # 4 arrow-text
    [230, 62, 74],    # 5 non-drivable-edge
    [235, 152, 52],   # 6 hatched
    [62, 134, 88],    # 7 sidewalk-verge
], dtype=np.float32)

TRAJ_COL = {
    "comfort": CYAN,
    "racing": RED,
    "drift": GOLD,
    "safety": (64, 212, 176),
    "eco": GREEN,
}


# ------------------------------------------------------------------ Guaranteed Crisp TrueType Fonts
_FONTS: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
_REG_FONT_PATH = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="normal"))
_BOLD_FONT_PATH = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _FONTS:
        p = _BOLD_FONT_PATH if bold else _REG_FONT_PATH
        _FONTS[key] = ImageFont.truetype(p, size)
    return _FONTS[key]


def draw_text_pil(canvas: np.ndarray, texts: list[tuple]) -> np.ndarray:
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    for item in texts:
        x, y, s, sz, col, bold = item[:6]
        anchor = item[6] if len(item) > 6 else "lt"
        dr.text((x, y), s, fill=tuple(int(c) for c in col), font=_font(sz, bold), anchor=anchor)
    return np.asarray(im)


def _rounded_rect(img: np.ndarray, x: int, y: int, w: int, h: int, fill, border=None, bw: int = 1) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
    if border is not None:
        cv2.rectangle(img, (x, y), (x + w, y + h), border, bw, cv2.LINE_AA)


# ------------------------------------------------------------------ BEV Coordinate Mapping
BEV_X_MIN, BEV_X_MAX = -28.0, 100.0
BEV_Y_MAX = 32.0


def ego_xy_to_panel(pts_xy: np.ndarray, pw: int, ph: int) -> np.ndarray:
    pts = np.asarray(pts_xy, dtype=np.float32)
    u = ((BEV_Y_MAX - pts[..., 1]) / (2.0 * BEV_Y_MAX)) * (pw - 1)
    v = ((BEV_X_MAX - pts[..., 0]) / (BEV_X_MAX - BEV_X_MIN)) * (ph - 1)
    return np.stack([u, v], axis=-1)


def render_bev_raster(probs: np.ndarray, coverage: np.ndarray, pw: int, ph: int, dim: float = 1.0) -> np.ndarray:
    rgb = np.tensordot(probs.transpose(1, 2, 0), CLASS_RGB, axes=([2], [0]))
    cov = np.clip(coverage, 0.0, 1.0)[..., None]
    unseen = np.array([15.0, 18, 26], dtype=np.float32)
    rgb = unseen * (1.0 - 0.85 * cov) + rgb * (0.15 + 0.85 * cov)
    if dim < 1.0:
        rgb = rgb * dim + np.array([11.0, 14.0, 20.0], dtype=np.float32) * (1.0 - dim)
    rgb = np.ascontiguousarray(np.clip(rgb[::-1, ::-1], 0, 255).astype(np.uint8))
    return cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_LINEAR)


def draw_bev_grid_and_car(panel: np.ndarray, ego_hist_xy: np.ndarray | None, pw: int, ph: int) -> None:
    cx, cy = ego_xy_to_panel(np.array([0.0, 0.0]), pw, ph).astype(int)
    px_per_m_x = ph / (BEV_X_MAX - BEV_X_MIN)
    px_per_m_y = pw / (2.0 * BEV_Y_MAX)
    for r_m in (20, 40, 60, 80):
        rx = int(round(r_m * px_per_m_y))
        ry = int(round(r_m * px_per_m_x))
        cv2.ellipse(panel, (cx, cy), (rx, ry), 0, 180, 360, (66, 80, 106), 1, cv2.LINE_AA)
    cv2.line(panel, (0, cy), (pw - 1, cy), (56, 68, 92), 1, cv2.LINE_AA)

    if ego_hist_xy is not None and len(ego_hist_xy) >= 2:
        pts = ego_xy_to_panel(ego_hist_xy, pw, ph).astype(np.int32)
        cv2.polylines(panel, [pts], False, (205, 228, 255), 2, cv2.LINE_AA)

    car_x = int(round(4.6 * px_per_m_x))
    car_y = int(round(1.9 * px_per_m_y))
    cv2.rectangle(panel, (cx - car_y // 2, cy - int(car_x * 0.65)), (cx + car_y // 2, cy + int(car_x * 0.35)), (12, 15, 22), -1)
    cv2.rectangle(panel, (cx - car_y // 2, cy - int(car_x * 0.65)), (cx + car_y // 2, cy + int(car_x * 0.35)), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(panel, (cx - car_y // 2 + 2, cy - int(car_x * 0.65)), (cx + car_y // 2 - 2, cy - int(car_x * 0.65)), CYAN, 2, cv2.LINE_AA)


# ------------------------------------------------------------------ Plausibility Gate & Clean Filtering
def _chamfer_fast(a: np.ndarray, b: np.ndarray) -> float:
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def filter_plausible_strings(
    strings: list[RoadString],
    probs: np.ndarray,
    coverage: np.ndarray,
    grid: RoadGrid,
    max_lanes: int = 10,
    max_bounds: int = 4,
    nms_m: float = 2.4,
) -> tuple[list[RoadString], set[int]]:
    """Keep ONLY physically grounded, high-plausibility, non-duplicate road strings locked onto live blend_v2."""
    p_road = probs[list(ROAD_SURFACE_CLASSES)].sum(axis=0)
    p_non = probs[5] + probs[7]

    lanes_scored: list[tuple[float, RoadString]] = []
    bounds_scored: list[tuple[float, RoadString]] = []
    crosswalks: list[RoadString] = []

    for st in strings:
        if len(st.samples) < 4 or st.arc_length < 6.0:
            continue
        # Only visualize strings inside active view window
        if float(st.samples[:, 0].max()) < -12.0 or float(st.samples[:, 0].min()) > 92.0:
            continue

        if st.kind == StringKind.CROSSWALK:
            if st.confidence >= 0.40:
                crosswalks.append(st)
            continue

        s_road = sample_field(p_road, st.samples, grid, cval=0.0)
        s_cov = sample_field(coverage, st.samples, grid, cval=0.0)
        s_non = sample_field(p_non, st.samples, grid, cval=0.0)
        mean_road = float(s_road.mean())
        mean_cov = float(s_cov.mean())
        mean_non = float(s_non.mean())

        if st.kind in (StringKind.BOUNDARY_LEFT, StringKind.BOUNDARY_RIGHT):
            # Keep only long, clean outer road-edge D-branes bordering the drivable corridor
            if st.arc_length >= 14.0 and (mean_road + mean_non) > 0.35 and mean_cov > 0.12:
                bounds_scored.append((st.arc_length * st.confidence, st))
            continue

        # Centerlines & Closed S1 rings: must lie on drivable road where observed (or genuinely imagine across low-cov blind zone!)
        if st.is_closed or st.kind == StringKind.ROUNDABOUT_RING:
            if mean_road >= 0.25 or st.confidence >= 0.65:
                lanes_scored.append((st.confidence + 0.6 + mean_road, st))
            continue

        obs_road_ok = (mean_road >= 0.30) and (mean_non <= 0.55)
        imag_shadow_ok = (mean_cov < 0.32) and (st.confidence >= 0.52) and (mean_road >= 0.12)
        if not (obs_road_ok or imag_shadow_ok):
            continue
        if st.confidence < 0.34:
            continue
        # Penalize excessive spaghetti curling (high Willmore roughness)
        mean_k = float(np.mean(np.abs(st.curvature))) if len(st.curvature) else 0.0
        if mean_k > 0.22:
            continue
        plaus = float(0.45 * st.confidence + 0.55 * mean_road + 0.12 * min(st.arc_length / 40.0, 1.0) - 0.8 * mean_k)
        lanes_scored.append((plaus, st))

    # NMS deduplication for lanes (descending plausibility)
    lanes_scored.sort(key=lambda x: -x[0])
    kept_lanes: list[RoadString] = []
    for _, st in lanes_scored:
        if any(_chamfer_fast(st.samples[::3], ex.samples[::3]) < nms_m for ex in kept_lanes):
            continue
        kept_lanes.append(st)
        if len(kept_lanes) >= max_lanes:
            break

    # NMS deduplication for D-brane boundaries
    bounds_scored.sort(key=lambda x: -x[0])
    kept_bounds: list[RoadString] = []
    for _, st in bounds_scored:
        if any(_chamfer_fast(st.samples[::3], ex.samples[::3]) < 2.2 for ex in kept_bounds):
            continue
        kept_bounds.append(st)
        if len(kept_bounds) >= max_bounds:
            break

    kept = kept_lanes + kept_bounds + crosswalks[:4]
    kept_ids = {s.string_id for s in kept}
    return kept, kept_ids


def sharpen_live_frame_for_ai(frame: TanitMapFrame, temp: float = 0.62) -> TanitMapFrame:
    """Calibrate soft live blend_v2 softmax outputs to match StringFormer's crisp training entropy distribution."""
    p = np.clip(frame.probs, 1e-5, 1.0)
    log_p = np.log(p) / temp
    log_p -= log_p.max(axis=0, keepdims=True)
    ep = np.exp(log_p)
    p_sharp = (ep / np.maximum(ep.sum(axis=0, keepdims=True), 1e-6)).astype(np.float32)
    return TanitMapFrame(
        probs=p_sharp,
        coverage=frame.coverage,
        grid=frame.grid,
        T_world_ego=frame.T_world_ego,
        timestamp_s=frame.timestamp_s,
        velocity_mps=frame.velocity_mps,
        yaw_rate_rps=frame.yaw_rate_rps,
        ego_history_xy=frame.ego_history_xy,
        source_model=frame.source_model,
    )


def draw_extracted_hypotheses_panel(
    probs: np.ndarray,
    coverage: np.ndarray,
    ego_hist_xy: np.ndarray | None,
    out,
    pw: int,
    ph: int,
) -> tuple[np.ndarray, list[tuple], list[RoadString]]:
    """Render Right Panel: Clean H0 Most Plausible MAP + Subtle H1/H2 Alternative Hypothesis Fan."""
    panel = render_bev_raster(probs, coverage, pw, ph, dim=0.58)
    draw_bev_grid_and_car(panel, ego_hist_xy, pw, ph)
    labels: list[tuple] = []

    h0 = out.map_hypothesis
    kept_h0, kept_ids = filter_plausible_strings(h0.strings, probs, coverage, CANONICAL_GRID, max_lanes=9, max_bounds=4, nms_m=2.4)
    h0_lanes = [s for s in kept_h0 if s.kind in (StringKind.CENTERLINE_OBSERVED, StringKind.CENTERLINE_IMAGINED, StringKind.ROUNDABOUT_RING)]

    # 1. Plausible Alternative Hypotheses (H1 & H2): draw ONLY clean drivable-grounded alternatives subtly underneath!
    overlay_alt = panel.copy()
    alt_colors = [MAG, GOLD]
    for hi, hyp in enumerate(out.hypotheses[1:3]):
        col = alt_colors[hi % len(alt_colors)]
        kept_alt, _ = filter_plausible_strings(hyp.strings, probs, coverage, CANONICAL_GRID, max_lanes=5, max_bounds=0, nms_m=2.8)
        for st in kept_alt:
            if st.kind not in (StringKind.CENTERLINE_OBSERVED, StringKind.CENTERLINE_IMAGINED, StringKind.ROUNDABOUT_RING):
                continue
            pts = ego_xy_to_panel(st.samples, pw, ph).astype(np.int32)
            for k in range(0, len(pts) - 1, 2):
                cv2.line(overlay_alt, tuple(pts[k]), tuple(pts[k + 1]), col, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay_alt, 0.32, panel, 0.68, 0.0, panel)

    # 2. Navigation Links ONLY between kept plausible H0 lanes!
    overlay_lk = panel.copy()
    for lk in h0.nav_links:
        if lk.src_id not in kept_ids or lk.dst_id not in kept_ids:
            continue
        if lk.connector_points is not None and len(lk.connector_points) >= 2:
            pts = ego_xy_to_panel(lk.connector_points, pw, ph).astype(np.int32)
            col = GOLD if lk.kind in (NavLinkKind.ROUNDABOUT_ENTER, NavLinkKind.ROUNDABOUT_EXIT) else GREEN
            cv2.polylines(overlay_lk, [pts], False, col, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay_lk, 0.72, panel, 0.28, 0.0, panel)

    # 3. Top-1 Most Plausible MAP Strings (razor-sharp!)
    glow = panel.copy()
    for st in kept_h0:
        pts = ego_xy_to_panel(st.samples, pw, ph).astype(np.int32)
        if len(pts) < 2:
            continue
        if st.kind in (StringKind.BOUNDARY_LEFT, StringKind.BOUNDARY_RIGHT):
            cv2.polylines(panel, [pts], False, RED, 2, cv2.LINE_AA)
        elif st.kind == StringKind.CROSSWALK:
            cv2.polylines(panel, [pts], False, (240, 245, 255), 3, cv2.LINE_AA)
        elif st.kind == StringKind.ROUNDABOUT_RING or st.is_closed:
            cv2.polylines(glow, [pts], True, GOLD, 9, cv2.LINE_AA)
            cv2.polylines(panel, [pts], True, GOLD, 3, cv2.LINE_AA)
        elif st.kind == StringKind.CENTERLINE_IMAGINED or st.imagination_score > 0.58:
            for k in range(0, len(pts) - 1, 2):
                cv2.line(panel, tuple(pts[k]), tuple(pts[k + 1]), MAG, 3, cv2.LINE_AA)
        else:
            cv2.polylines(glow, [pts], False, CYAN, 7, cv2.LINE_AA)
            cv2.polylines(panel, [pts], False, CYAN, 2, cv2.LINE_AA)
            mid = len(pts) // 2
            if mid + 2 < len(pts):
                cv2.arrowedLine(panel, tuple(pts[mid]), tuple(pts[mid + 2]), (245, 252, 255), 2, cv2.LINE_AA, tipLength=0.6)
    cv2.addWeighted(glow, 0.28, panel, 0.72, 0.0, panel)

    # 4. Optimal Physical Trajectories — re-plan on ONLY the clean forward-monotonic plausible H0 corridor!
    clean_trajs = _plan_clean_forward_trajectories(h0_lanes, probs, out.ego_velocity_mps)
    for mode, thick in (("drift", 2), ("comfort", 3), ("racing", 3)):
        tr = clean_trajs.get(mode)
        if tr is None or len(tr.points) < 3:
            continue
        pts = ego_xy_to_panel(tr.points, pw, ph).astype(np.int32)
        cv2.polylines(panel, [pts], False, TRAJ_COL[mode], thick, cv2.LINE_AA)

    # 5. Observed Road Arrows (only inside drivable road)
    p_road = probs[list(ROAD_SURFACE_CLASSES)].sum(axis=0)
    shown_arr = 0
    for arr in h0.arrows:
        if shown_arr >= 6:
            break
        r_val = float(sample_field(p_road, arr.position[None], CANONICAL_GRID, cval=0.0)[0])
        if r_val < 0.30:
            continue
        p0 = ego_xy_to_panel(arr.position, pw, ph).astype(np.int32)
        p1 = ego_xy_to_panel(arr.position + 3.5 * arr.direction, pw, ph).astype(np.int32)
        cv2.arrowedLine(panel, tuple(p0), tuple(p1), GOLD, 2, cv2.LINE_AA, tipLength=0.45)
        shown_arr += 1

    # 6. Top-2 Clean Cobordism Vertices inside drivable corridor
    verts = [v for v in h0.vertices if float(sample_field(p_road, v.center[None], CANONICAL_GRID, cval=0.0)[0]) >= 0.25]
    verts.sort(key=lambda v: (v.kind.value != "roundabout_hub", -v.confidence))
    for v in verts[:2]:
        uv = ego_xy_to_panel(v.center, pw, ph).astype(int)
        if 24 < uv[0] < pw - 24 and 24 < uv[1] < ph - 24:
            col = GOLD if "roundabout" in v.kind.value else (CYAN if "split" in v.kind.value else (MAG if "merge" in v.kind.value else RED))
            cv2.circle(panel, (int(uv[0]), int(uv[1])), 9, col, 2, cv2.LINE_AA)
            tag = f"{v.kind.value.upper().replace('_', ' ')} ({v.confidence:.2f})"
            bx = int(np.clip(uv[0] - 74, 6, pw - 160))
            by = int(np.clip(uv[1] - 28, 6, ph - 24))
            _rounded_rect(panel, bx, by, 152, 20, (12, 16, 26), col, 1)
            labels.append((bx + 76, by + 10, tag, 10, col, True, "mm"))

    return panel, labels, h0_lanes, clean_trajs


def _plan_clean_forward_trajectories(
    h0_lanes: list[RoadString],
    probs: np.ndarray,
    ego_v: float,
) -> dict:
    """Plan silky-smooth, strictly forward-monotonic 5-mode trajectories on the best plausible H0 ego corridor."""
    from scipy.ndimage import gaussian_filter1d
    from tanitroad.trajectories.planner import plan_trajectory_suite

    # Pick the single cleanest forward lane nearest ego (x in [0, 75], progressing forward)
    best_pts = None
    best_score = -1e9
    for st in h0_lanes:
        if st.is_closed or len(st.samples) < 6:
            continue
        pts = st.samples.copy()
        if pts[-1, 0] < pts[0, 0]:
            pts = pts[::-1]
        # Keep monotonically advancing forward segment
        fwd = pts[(pts[:, 0] >= -2.0) & (pts[:, 0] <= 80.0)]
        if len(fwd) < 5 or (fwd[-1, 0] - fwd[0, 0]) < 12.0:
            continue
        d_ego = float(np.min(np.linalg.norm(fwd - np.array([8.0, 0.0]), axis=-1)))
        lat0 = abs(float(fwd[np.argmin(np.abs(fwd[:, 0] - 5.0)), 1]))
        sc = float(fwd[-1, 0] - fwd[0, 0]) - 2.5 * d_ego - 1.8 * lat0 + 15.0 * st.confidence
        if sc > best_score:
            best_score = sc
            best_pts = fwd

    if best_pts is None:
        return {}

    # Anchor smoothly from ego origin (0, 0) into the selected corridor with strictly increasing x
    order = np.argsort(best_pts[:, 0])
    best_pts = best_pts[order]
    xs_u, idx_u = np.unique(np.round(best_pts[:, 0], 1), return_index=True)
    ys_u = best_pts[idx_u, 1]
    if len(xs_u) < 4 or xs_u[-1] < 14.0:
        return {}
    x_grid = np.linspace(0.0, float(min(xs_u[-1], 72.0)), 48)
    y_interp = np.interp(x_grid, xs_u, ys_u)
    # Blend smoothly from y=0 at x=0 into lane centerline over first 10 m
    blend = np.clip(x_grid / 10.0, 0.0, 1.0)
    y_smooth = gaussian_filter1d(blend * y_interp, sigma=2.2)
    ref_xy = np.stack([x_grid, y_smooth], axis=-1)

    dummy_str = RoadString(
        string_id=0, kind=StringKind.CENTERLINE_OBSERVED, control_points=ref_xy[::6],
        samples=ref_xy, tangents=np.zeros_like(ref_xy), curvature=np.zeros(len(ref_xy)),
        arc_length=float(np.linalg.norm(np.diff(ref_xy, axis=0), axis=-1).sum()),
        width=3.6, confidence=0.9,
    )
    try:
        return plan_trajectory_suite([dummy_str], [], ego_velocity_mps=max(ego_v, 6.0))
    except Exception:
        return {}


# ------------------------------------------------------------------ Clean Automotive-Grade Front-Camera AR Ribbon
def project_clean_ar_on_camera(
    cam_rgb: np.ndarray,
    clean_trajs: dict,
    h0_lanes: list[RoadString],
    cam_rig_gpu: dict,
    project_fn,
    src_w: int,
    src_h: int,
) -> np.ndarray:
    """Project ONLY the clean forward-monotonic Top-1 MAP Ego Corridor Ribbon + Racing line onto road z=0."""
    H_img, W_img = cam_rgb.shape[:2]
    sx, sy = W_img / float(src_w), H_img / float(src_h)
    ar = cam_rgb.copy()

    def _proj(xy_pts: np.ndarray) -> np.ndarray | None:
        m = (xy_pts[:, 0] >= 5.0) & (xy_pts[:, 0] <= 52.0) & (np.abs(xy_pts[:, 1]) <= 14.0)
        p = xy_pts[m]
        if len(p) < 2:
            return None
        pts3 = np.zeros((len(p), 3), dtype=np.float32)
        pts3[:, 0], pts3[:, 1] = p[:, 0], p[:, 1]
        t3 = torch.from_numpy(pts3).to(cam_rig_gpu["T"].device).view(1, -1, 3)
        with torch.no_grad():
            uv, valid, _, _ = project_fn(cam_rig_gpu, t3)
        uv_np = uv[0, 0].cpu().numpy()[valid[0, 0].cpu().numpy().astype(bool)]
        if len(uv_np) < 2:
            return None
        uv_np[:, 0] *= sx
        uv_np[:, 1] *= sy
        in_b = (uv_np[:, 0] >= 0) & (uv_np[:, 0] <= W_img - 1) & (uv_np[:, 1] >= int(H_img * 0.44)) & (uv_np[:, 1] <= int(H_img * 0.86))
        uv_np = uv_np[in_b]
        return np.round(uv_np).astype(np.int32) if len(uv_np) >= 2 else None

    tr_c = clean_trajs.get("comfort")
    if tr_c is not None and len(tr_c.points) >= 4:
        pts = tr_c.points
        tang = np.gradient(pts, axis=0)
        nrm = np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-6
        u_t = tang / nrm
        u_n = np.stack([-u_t[:, 1], u_t[:, 0]], axis=-1)
        left_p = _proj(pts + 1.45 * u_n)
        right_p = _proj(pts - 1.45 * u_n)
        if left_p is not None and right_p is not None and len(left_p) >= 2 and len(right_p) >= 2:
            poly = np.vstack([left_p, right_p[::-1]])
            cv2.fillPoly(ar, [poly], (0, 175, 225))
            cv2.polylines(ar, [left_p], False, CYAN, 2, cv2.LINE_AA)
            cv2.polylines(ar, [right_p], False, CYAN, 2, cv2.LINE_AA)
        center_p = _proj(pts)
        if center_p is not None:
            cv2.polylines(ar, [center_p], False, (235, 250, 255), 2, cv2.LINE_AA)

    tr_r = clean_trajs.get("racing")
    if tr_r is not None:
        pix = _proj(tr_r.points)
        if pix is not None:
            cv2.polylines(ar, [pix], False, RED, 3, cv2.LINE_AA)

    return cv2.addWeighted(ar, 0.38, cam_rgb, 0.62, 0.0)


# ------------------------------------------------------------------ Live Multi-Hypothesis Telemetry HUD
def build_telemetry_hud(
    out,
    n_kept_lanes: int,
    speed_mps: float,
    yaw_rps: float,
    blend_ms: float,
    w: int,
    h: int,
) -> np.ndarray:
    hud = np.full((h, w, 3), PANEL, dtype=np.uint8)
    cv2.rectangle(hud, (0, 0), (w - 1, h - 1), BORDER, 1)
    texts: list[tuple] = []

    h0 = out.map_hypothesis
    s = h0.strf_summary

    # Section 1: Ranked Plausible Hypotheses (Gibbs Path-Integral Posterior)
    texts.append((18, 16, "MOST PLAUSIBLE WORLDSHEET HYPOTHESES  (Gibbs String Path Integral)", 15, CYAN, True))
    hyps = out.hypotheses[:3]
    h_cols = [CYAN, MAG, GOLD]
    h_names = ["H0: Hybrid-STRF MAP (Top-1)", "H1: AI-StringFormer Imag.", "H2: Algo-STRF Geometric"]
    for i, hyp in enumerate(hyps):
        yy = 48 + i * 44
        col = h_cols[i % len(h_cols)]
        lbl = h_names[i] if i < len(h_names) else f"H{i}: {hyp.description[:26]}"
        texts.append((20, yy, lbl, 13, FG if i == 0 else MUTED, i == 0))
        bx, bw = 278, 378
        _rounded_rect(hud, bx, yy - 1, bw, 20, (14, 18, 28), BORDER, 1)
        fill_w = max(4, int(round(bw * float(np.clip(hyp.posterior_weight, 0.0, 1.0)))))
        cv2.rectangle(hud, (bx + 1, yy), (bx + fill_w - 1, yy + 18), col, -1)
        texts.append((bx + bw + 14, yy + 1, f"{hyp.posterior_weight*100:4.1f}%  (S={hyp.worldsheet_action:.2f})", 13, col, True))

    cv2.line(hud, (16, 186), (w - 16, 186), BORDER, 1)

    # Section 2: Top Environment Classifications (Left Half) + STRF Invariants (Right Half)
    texts.append((18, 198, "DETECTED ROAD ENVIRONMENT", 14, GOLD, True))
    envs = sorted(h0.environments.items(), key=lambda kv: -kv[1])[:4]
    for i, (ek, ev) in enumerate(envs):
        yy = 228 + i * 32
        texts.append((20, yy, ek.replace("_", " ").title()[:20], 13, FG, i == 0))
        bx, bw = 185, 170
        _rounded_rect(hud, bx, yy, bw, 16, (14, 18, 28), BORDER, 1)
        fw = max(3, int(round(bw * float(np.clip(ev, 0.0, 1.0)))))
        cv2.rectangle(hud, (bx + 1, yy + 1), (bx + fw - 1, yy + 15), GOLD if i == 0 else BLUE, -1)
        texts.append((bx + bw + 10, yy, f"{ev*100:4.0f}%", 12, GOLD if i == 0 else MUTED, True))

    rx = 425
    cv2.line(hud, (rx - 14, 196), (rx - 14, 362), BORDER, 1)
    texts.append((rx, 198, "STRING-THEORETIC INVARIANTS (H0 MAP)", 14, MAG, True))
    obs_pct = int(round(s.observable_fraction * 100))
    aug_pct = 100 - obs_pct
    rows = [
        ("Plausible Active Lanes", f"{n_kept_lanes} C2 lanes  |  {s.n_closed_strings} S1 rings", CYAN),
        ("Nav Links / Arrows", f"{len(h0.nav_links)} links  |  {len(h0.arrows)} arrows", GREEN),
        ("Betti & Euler Invariants", f"b0={s.betti_0}, b1={s.betti_1}  |  chi={s.euler_characteristic:+d}", GOLD),
        ("Artin Braid / Obs vs Imag", f"B_N={s.braid_complexity}  |  {obs_pct}% obs / {aug_pct}% imag", MAG),
    ]
    for i, (k, v, col) in enumerate(rows):
        yy = 228 + i * 32
        texts.append((rx, yy, k, 12, MUTED, False))
        texts.append((w - 18, yy, v, 12, col, True, "rt"))

    cv2.line(hud, (16, 368), (w - 16, 368), BORDER, 1)

    # Section 3: 5-Mode Trajectory Telemetry + Compact Legend
    texts.append((18, 380, "5-MODE OPTIMAL TRAJECTORIES & LIVE PIPELINE TELEMETRY", 14, GREEN, True))
    tr_c = h0.trajectories.get("comfort")
    tr_r = h0.trajectories.get("racing")
    tr_d = h0.trajectories.get("drift")
    c_txt = f"Comfort: v={tr_c.velocities.mean():.1f} m/s, a_lat <= {np.max(np.abs(tr_c.lat_accel)):.1f} m/s2" if tr_c is not None else "Comfort: standby"
    r_txt = f"Ideal Racing: v_max={tr_r.velocities.max():.1f} m/s (t={tr_r.timestamps[-1]:.1f}s)" if tr_r is not None else "Racing: standby"
    d_txt = f"Pacejka Drift: |beta|_max={np.degrees(np.max(np.abs(tr_d.slip_angles))):.1f} deg" if tr_d is not None else "Drift: standby"
    texts.append((20, 408, f"{c_txt}   |   {r_txt}", 12, CYAN, False))
    texts.append((20, 434, f"{d_txt}   |   blend_v2: {blend_ms:.0f} ms   |   Ego v={speed_mps:.1f} m/s, w={math.degrees(yaw_rps):+.1f} deg/s", 12, GOLD, False))

    leg = [
        ("H0 Observed C2", CYAN), ("H0 Imagined", MAG), ("S1 Ring", GOLD),
        ("D-Brane Curb", RED), ("Nav Link", GREEN), ("H1/H2 Alt Fan", (185, 145, 220)),
    ]
    lx = 20
    for name, col in leg:
        cv2.rectangle(hud, (lx, h - 34), (lx + 14, h - 20), col, -1)
        texts.append((lx + 20, h - 34, name, 12, FG, False))
        lx += 134

    return draw_text_pil(hud, texts)


# ------------------------------------------------------------------ Helper: Decode Selected MP4 Frames
def decode_mp4_frames(mp4_path: Path, frame_indices: np.ndarray, out_size=(960, 540)) -> list[np.ndarray]:
    ow, oh = out_size
    cmd = [
        "ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4_path),
        "-vf", f"scale={ow}:{oh}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=ow * oh * 3 * 4)
    need: dict[int, list[int]] = {}
    for j, k in enumerate(frame_indices.tolist()):
        need.setdefault(int(k), []).append(j)
    out: list[np.ndarray | None] = [None] * len(frame_indices)
    fsz = ow * oh * 3
    last = int(frame_indices.max())
    n = 0
    while n <= last:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz:
            break
        if n in need:
            img = np.frombuffer(buf, np.uint8).reshape(oh, ow, 3).copy()
            for j in need[n]:
                out[j] = img
        n += 1
    p.stdout.close()
    p.kill()
    p.wait()
    last_good = next((x for x in out if x is not None), np.zeros((oh, ow, 3), np.uint8))
    return [x if x is not None else last_good for x in out]


def load_calib_for_clips(clip_ids: list[str], corpus_dir: Path, token: str) -> dict:
    from huggingface_hub import hf_hub_download
    from tanitmap.geometry.cameras import ftheta, quat_to_R, se3

    intr_p = hf_hub_download("Sayood/tanitad-v7-training-corpus", "calibration/camera_intrinsics.parquet",
                             repo_type="dataset", token=token, local_dir=str(corpus_dir))
    extr_p = hf_hub_download("Sayood/tanitad-v7-training-corpus", "calibration/sensor_extrinsics.parquet",
                             repo_type="dataset", token=token, local_dir=str(corpus_dir))
    intr = pd.read_parquet(intr_p)
    extr = pd.read_parquet(extr_p).set_index(["clip_id", "sensor_name"])

    out = {}
    cid_set = set(clip_ids)
    for r in intr.itertuples(index=False):
        if r.clip_id not in cid_set or r.camera_name != "camera_front_wide_120fov":
            continue
        e = extr.loc[(r.clip_id, r.camera_name)]
        T = se3(quat_to_R(e.qx, e.qy, e.qz, e.qw), [e.x, e.y, e.z])
        fw = [float(getattr(r, f"fw_poly_{k}")) for k in range(5)]
        bw = [float(getattr(r, f"bw_poly_{k}")) for k in range(5)]
        cam = ftheta(int(r.width), int(r.height), float(r.cx), float(r.cy), fw, bw, T)
        out[r.clip_id] = {
            "width": int(r.width), "height": int(r.height), "cx": float(r.cx), "cy": float(r.cy),
            "fw": fw + [0.0], "bw": bw + [0.0], "max_theta": float(cam.max_theta[0]), "T": T,
        }
    return out


def make_cam_rig(c: dict, scale: float, device: torch.device) -> dict:
    fw = np.array(c["fw"], np.float32) * scale
    k = np.arange(6, dtype=np.float32)
    bw = np.array(c["bw"], np.float32) / (scale ** k)
    T_t = torch.as_tensor(c["T"], dtype=torch.float32, device=device)
    return {
        "kind": torch.zeros((1, 1), dtype=torch.long, device=device),
        "size": torch.tensor([[[c["width"] * scale, c["height"] * scale]]], dtype=torch.float32, device=device),
        "pp": torch.tensor([[[(c["cx"] + 0.5) * scale - 0.5, (c["cy"] + 0.5) * scale - 0.5]]], dtype=torch.float32, device=device),
        "fw": torch.from_numpy(fw).to(device)[None, None],
        "bw": torch.from_numpy(bw).to(device)[None, None],
        "max_theta": torch.tensor([[float(c["max_theta"])]], dtype=torch.float32, device=device),
        "T": T_t[None, None],
    }


def main() -> None:
    t0 = time.time()
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN required!"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from huggingface_hub import hf_hub_download
    from tanitmap.data.batch import CROP_RATIO_REAL, crop_real, r32, scale_rig, stretch_band
    from tanitmap.eval.runner import load_checkpoint
    from tanitmap.geometry.bev import se2_from_se3
    from tanitmap.geometry.project import project as cam_project
    from tanitmap.models.mapper import crop_gt

    ckpt_dir = WORK / "data" / "tanitmap_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    blend_pt = hf_hub_download("Sayood/tanitmapping-blend-v2", "blend_v2.pt", repo_type="model", token=token, local_dir=str(ckpt_dir))
    blend_model, _ = load_checkpoint(blend_pt, dev=str(device))
    prep = (blend_model.m1.cfg.extra or {}).get("prep") or {}
    print(f"Loaded LIVE TanitMapping blend_v2 OK | prep={prep}", flush=True)

    runs_dir = WORK / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sf_pt = runs_dir / "stringformer_full.pt"
    if not sf_pt.exists():
        hf_hub_download("Sayood/tanitroad-checkpoints-v1", "stringformer_full.pt", repo_type="model", token=token, local_dir=str(runs_dir))
    sd = torch.load(str(sf_pt), map_location="cpu", weights_only=False)
    sf_model = TanitStringFormer(StringFormerConfig(**sd["cfg"]))
    sf_model.load_state_dict(sd["ema"])
    ai_ext = TanitAIExtractor(sf_model, device=str(device), plan_trajectories=False)
    hyb_ext = TanitHybridExtractor(ai_ext, algo_extractor=TanitAlgoExtractor(n_hypotheses=1, plan_trajectories=False), plan_trajectories=False)
    print("Loaded TanitHybrid-STRF OK!", flush=True)

    corpus_dir = WORK / "data" / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = WORK / "data" / "sam3_shard0"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_p = hf_hub_download("Sayood/tanitad-sam3-gt-v3", "shards/sam3_gt_v3_000.tar", repo_type="dataset", token=token, local_dir=str(shard_dir))

    meta_by_sha: dict[str, dict] = {}
    for fn, sp in [("labels/s2_labels_v8_eval.jsonl.gz", "eval"), ("labels/s2_labels_v8_train.jsonl.gz", "train")]:
        lp = hf_hub_download("Sayood/tanitad-v7-training-corpus", fn, repo_type="dataset", token=token, local_dir=str(corpus_dir))
        with gzip.open(lp, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cid = r["clip_id"]
                s12 = hashlib.sha256(cid.encode()).hexdigest()[:12]
                cited = list((r.get("tac_SIT") or {}).get("cited") or [])
                meta_by_sha[s12] = {"clip_id": cid, "sha12": s12, "split": sp, "tags": cited}

    candidates = []
    with tarfile.open(shard_p, "r") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".npz"):
                continue
            sha = Path(m.name).name.split(".")[0]
            meta = meta_by_sha.get(sha)
            if not meta:
                continue
            raw = tf.extractfile(m).read()
            z = np.load(io.BytesIO(raw))
            if "T_world_rig" not in z or "cam_frame_idx" not in z:
                continue
            poses = z["T_world_rig"].astype(np.float64)
            disp = float(np.linalg.norm(poses[-1, :2, 3] - poses[0, :2, 3]))
            if disp < 45.0:
                continue
            candidates.append({
                "meta": meta, "disp": disp, "poses": poses,
                "cam_frame_idx": z["cam_frame_idx"].astype(np.int64),
                "t_img_us": z["t_img_us"].astype(np.int64) if "t_img_us" in z else np.arange(len(poses), dtype=np.int64) * 100_000,
            })

    chosen = []
    used = set()
    for tag, pretty in [
        ("roundabout", "Real Roundabout Navigation"),
        ("intersection", "Real Urban Intersection"),
        ("crosswalk", "Real Multi-Lane Highway / Corridor"),
    ]:
        pool = [c for c in candidates if tag in c["meta"]["tags"] and c["meta"]["sha12"] not in used]
        pool.sort(key=lambda c: (c["meta"]["split"] != "eval", -c["disp"]))
        if pool:
            chosen.append((pretty, pool[0]))
            used.add(pool[0]["meta"]["sha12"])

    print("Selected clips:", [(lbl, c["meta"]["sha12"], c["meta"]["split"], round(c["disp"], 1)) for lbl, c in chosen], flush=True)
    calibs = load_calib_for_clips([c["meta"]["clip_id"] for _, c in chosen], corpus_dir, token)

    out_dir = WORK / "media_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "tanitroad_realtime_cam_map_extract.mp4"
    writer = imageio.get_writer(str(out_mp4), fps=FPS, codec="libx264", quality=8, macro_block_size=8)

    LEFT_X, LEFT_W = 14, 836
    CAM_Y, CAM_H = 62, 470
    HUD_Y, HUD_H = 544, 522
    MID_X, MID_W = 864, 514
    RGT_X, RGT_W = 1392, 514
    BEV_Y, BEV_H = 88, 978

    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    try:
        for clip_idx, (pretty_title, c) in enumerate(chosen):
            cid, sha = c["meta"]["clip_id"], c["meta"]["sha12"]
            if cid not in calibs:
                continue
            mp4_p = Path(hf_hub_download("Sayood/tanitad-v7-training-corpus", f"camera/{cid}.mp4",
                                         repo_type="dataset", token=token, local_dir=str(corpus_dir)))

            n_frames = min(90, len(c["poses"]))  # 9.0 s @ 10 Hz per clip = 27.0 s ultra-crisp showcase!
            fidx = c["cam_frame_idx"][:n_frames]
            poses = c["poses"][:n_frames]
            t_us_arr = c["t_img_us"][:n_frames]
            rgb_frames = decode_mp4_frames(mp4_p, fidx, out_size=(960, 540))

            cal = calibs[cid]
            src_rig_960 = make_cam_rig(cal, 960.0 / cal["width"], device)
            src_rig_full = make_cam_rig(cal, 1.0, device)
            T_se2_all = se2_from_se3(torch.from_numpy(poses).to(device).double())

            buf = EgoStabilizedTanitBuffer(CANONICAL_GRID)
            state, geo = None, None
            in_scale = float(prep.get("in_scale", 1.0))
            use_stretch = prep.get("band") == "stretch"

            print(f"\n>>> Rendering Clip {clip_idx+1}/{len(chosen)}: {pretty_title} ({sha}, {n_frames} frames @ 10Hz real-time) <<<", flush=True)
            for ti in range(n_frames):
                img_rgb = rgb_frames[ti]
                t_im = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0
                rig = {k: v.clone() for k, v in src_rig_960.items()}
                if abs(in_scale - 1.0) > 1e-3:
                    Ws = r32(960 * in_scale)
                    Hs = int(round(540 * Ws / 960))
                    t_im = F.interpolate(t_im, size=(Hs, Ws), mode="bilinear", antialias=in_scale < 1.0, align_corners=False)
                    rig = scale_rig(rig, Ws / 960.0)
                if use_stretch:
                    imgs_in, rig_in = stretch_band(t_im, rig, r32(t_im.shape[-1] * CROP_RATIO_REAL))
                else:
                    imgs_in, rig_in = crop_real(t_im, rig)

                if geo is None:
                    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
                        geo = blend_model.m1.geometry(rig_in, tuple(imgs_in.shape[-2:]))

                if state is None:
                    Tp, dt_t = None, torch.zeros(1, device=device)
                else:
                    Tp = (torch.linalg.inv(T_se2_all[ti]) @ T_se2_all[ti - 1]).float()[None]
                    dt_s = max(0.02, float(t_us_arr[ti] - t_us_arr[ti - 1]) / 1e6)
                    dt_t = torch.tensor([dt_s], device=device, dtype=torch.float32)

                tb0 = time.perf_counter()
                with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
                    out_b, state = blend_model.step(imgs_in, rig_in, state, Tp, dt_t, None, geo=geo)
                    pr_02 = torch.softmax(crop_gt(out_b["logits"]).float(), dim=1)[0].cpu().numpy()
                blend_ms = (time.perf_counter() - tb0) * 1000.0

                T_we = T_se2_all[ti].cpu().numpy()
                ts_s = float(t_us_arr[ti] - t_us_arr[0]) / 1e6
                frame = buf.update(pr_02, TANIT_BLEND_V2_GRID, T_we, ts_s)

                # Sharpen live blend_v2 softmax distribution for StringFormer + extract via Hybrid-STRF
                frame_ai = sharpen_live_frame_for_ai(frame, temp=0.62)
                ext_out = hyb_ext.extract(frame_ai)

                canvas = np.full((H_OUT, W_OUT, 3), BG, dtype=np.uint8)
                _rounded_rect(canvas, 14, 8, W_OUT - 28, 46, CARD, BORDER, 1)

                # Right Panel first so we get clean plausibility-gated H0 lanes & silky forward trajectories!
                _rounded_rect(canvas, RGT_X, 62, RGT_W, 24, CARD, BORDER, 1)
                bev_rgt, rgt_labels, h0_lanes, clean_trajs = draw_extracted_hypotheses_panel(frame.probs, frame.coverage, frame.ego_history_xy, ext_out, RGT_W, BEV_H)
                ext_out.map_hypothesis.trajectories = clean_trajs
                canvas[BEV_Y:BEV_Y + BEV_H, RGT_X:RGT_X + RGT_W] = bev_rgt
                cv2.rectangle(canvas, (RGT_X, BEV_Y), (RGT_X + RGT_W, BEV_Y + BEV_H), CYAN, 1)

                # Center Panel: Live TanitMap blend_v2
                _rounded_rect(canvas, MID_X, 62, MID_W, 24, CARD, BORDER, 1)
                bev_mid = render_bev_raster(frame.probs, frame.coverage, MID_W, BEV_H, dim=1.0)
                draw_bev_grid_and_car(bev_mid, frame.ego_history_xy, MID_W, BEV_H)
                canvas[BEV_Y:BEV_Y + BEV_H, MID_X:MID_X + MID_W] = bev_mid
                cv2.rectangle(canvas, (MID_X, BEV_Y), (MID_X + MID_W, BEV_Y + BEV_H), BLUE, 1)

                # Left-Top Panel: Real Front Camera + Clean Calibrated AR Corridor Ribbon
                cam_disp = cv2.resize(img_rgb, (LEFT_W, CAM_H), interpolation=cv2.INTER_AREA)
                cam_ar = project_clean_ar_on_camera(cam_disp, clean_trajs, h0_lanes, src_rig_full, cam_project, cal["width"], cal["height"])
                canvas[CAM_Y:CAM_Y + CAM_H, LEFT_X:LEFT_X + LEFT_W] = cam_ar
                cv2.rectangle(canvas, (LEFT_X, CAM_Y), (LEFT_X + LEFT_W, CAM_Y + CAM_H), CYAN, 1)
                _rounded_rect(canvas, LEFT_X + 10, CAM_Y + 10, 395, 26, (10, 14, 22), CYAN, 1)
                _rounded_rect(canvas, LEFT_X + 10, CAM_Y + CAM_H - 34, 385, 24, (10, 14, 22), BORDER, 1)

                # Left-Bottom Panel: Live Multi-Hypothesis Telemetry HUD
                hud = build_telemetry_hud(ext_out, len(h0_lanes), frame.velocity_mps, frame.yaw_rate_rps, blend_ms, LEFT_W, HUD_H)
                canvas[HUD_Y:HUD_Y + HUD_H, LEFT_X:LEFT_X + LEFT_W] = hud

                top_texts = [
                    (26, 31, "TanitString Real-Time  |  Front Camera -> TanitMap (blend_v2) -> Extracted Roads (Plausible Hypotheses)", 15, FG, True, "lm"),
                    (W_OUT - 26, 31, f"Clip {clip_idx+1}/{len(chosen)}: {pretty_title} ({sha}) | t={ts_s:4.1f}s | 10 Hz REAL TIME", 13, CYAN, True, "rm"),
                    (LEFT_X + 20, CAM_Y + 23, "1. LIVE FRONT CAMERA (camera_front_wide_120fov)", 12, CYAN, True, "lm"),
                    (LEFT_X + 20, CAM_Y + CAM_H - 22, "Calibrated f-theta AR: H0 Ego Corridor & Optimal Trajectories", 11, GOLD, False, "lm"),
                    (MID_X + MID_W // 2, 74, "2. LIVE TANITMAP (Sayood/tanitmapping-blend-v2)", 13, BLUE, True, "mm"),
                    (RGT_X + RGT_W // 2, 74, "3. EXTRACTED ROADS | TOP PLAUSIBLE HYPOTHESES (H0 + H1/H2)", 13, CYAN, True, "mm"),
                ]
                for lx, ly, s_txt, sz, col, bld, anc in rgt_labels:
                    top_texts.append((RGT_X + lx, BEV_Y + ly, s_txt, sz, col, bld, anc))
                canvas = draw_text_pil(canvas, top_texts)

                writer.append_data(canvas)
                if ti in (40, 80):
                    Image.fromarray(canvas).save(preview_dir / f"clip{clip_idx+1}_f{ti:03d}.png")
                if (ti + 1) % 30 == 0 or ti == n_frames - 1:
                    print(f"  Clip {clip_idx+1} frame {ti+1:3d}/{n_frames} | blend={blend_ms:.0f}ms | kept_lanes={len(h0_lanes)} | H0={ext_out.hypotheses[0].posterior_weight*100:.0f}% | elapsed={time.time()-t0:.0f}s", flush=True)

            mp4_p.unlink(missing_ok=True)
    finally:
        writer.close()

    print(f"\nREALTIME_CAM_MAP_EXTRACT_VIDEO_COMPLETE -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
