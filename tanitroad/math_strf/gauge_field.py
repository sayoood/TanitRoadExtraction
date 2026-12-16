"""U(1)/Z2 Driving-Direction Gauge Field and Chan-Paton D-Brane Lane Quantization.

Two key string-theoretic innovations:
1. Chan-Paton D-Brane Lane Quantization:
   Even when a road has NO visible lane markings (unmarked rural/residential road or worn paint),
   the separation W(s) between the left and right non-drivable D-brane road edges quantizes the
   multiplicity N(s) of parallel lanes, and inter-string steric repulsion spaces N smooth lane
   hypotheses evenly across the drivable manifold with explicit epistemic imagination scores.
2. U(1)/Z2 Driving-Direction Gauge Field A(x, y):
   Establishes consistent directed traffic flow along every string from:
     - Ego-motion velocity history (strongest gauge-fixing constraint near the ego lane!)
     - Detected road arrows
     - Right-hand / left-hand traffic conventions across multi-lane bundles
     - Smooth harmonic diffusion over the drivable manifold
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from ..tanit_bridge.grid import RoadGrid
from .polyakov_action import RoadMetricField, sample_field
from .splines import evaluate_bspline, fit_polyakov_bspline


def build_ego_gauge_field(
    metric: RoadMetricField,
    ego_history_xy: np.ndarray,
    ego_velocity_mps: float = 10.0,
    ai_gauge_field: np.ndarray | None = None,
) -> np.ndarray:
    """Construct a dense 2D unit driving-direction gauge field A(x, y) of shape (2, H, W).

    When an AI-predicted gauge field is provided (Hybrid mode), fuses it precision-weighted with
    the ego-motion kinematic gauge constraint.
    """
    grid = metric.grid
    H, W = grid.H, grid.W
    ax = np.zeros((H, W), dtype=np.float32)
    ay = np.zeros((H, W), dtype=np.float32)
    wt = np.zeros((H, W), dtype=np.float32)

    # Seed from ego trajectory (past poses transformed to current ego frame + forward extrapolation)
    hist = np.asarray(ego_history_xy, dtype=np.float64)
    if hist.ndim == 2 and hist.shape[0] >= 2:
        diffs = np.diff(hist, axis=0)
        norms = np.linalg.norm(diffs, axis=-1, keepdims=True)
        valid = norms[:, 0] > 1e-3
        if valid.any():
            mids = 0.5 * (hist[:-1][valid] + hist[1:][valid])
            dirs = diffs[valid] / norms[valid]
            rc = grid.xy_to_rc(mids)
            for (r, c), (tx, ty) in zip(rc, dirs):
                ri, ci = int(round(r)), int(round(c))
                if 0 <= ri < H and 0 <= ci < W:
                    ax[ri, ci] += float(tx) * 4.0
                    ay[ri, ci] += float(ty) * 4.0
                    wt[ri, ci] += 4.0

    # Ego origin always moves along +x in rig frame when forward speed > 0.3 m/s
    ego_rc = grid.xy_to_rc(np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]]))
    ego_w = 5.0 if ego_velocity_mps > 0.3 else 1.5
    for r, c in ego_rc:
        ri, ci = int(round(r)), int(round(c))
        if 0 <= ri < H and 0 <= ci < W:
            ax[ri, ci] += ego_w
            wt[ri, ci] += ego_w

    # Harmonic diffusion across drivable manifold (multi-scale Gaussian propagation)
    ax_s = gaussian_filter(ax, sigma=14.0) + 0.5 * gaussian_filter(ax, sigma=5.0)
    ay_s = gaussian_filter(ay, sigma=14.0) + 0.5 * gaussian_filter(ay, sigma=5.0)
    # Weak forward default prior so far-field cells never have zero norm
    ax_s += 0.08 * metric.drivable_prob

    if ai_gauge_field is not None:
        # Fuse AI gauge field strongly where ego history has low direct weight
        ego_conf = np.clip(gaussian_filter(wt, sigma=4.0) / 1.5, 0.0, 0.85)
        ax_s = ego_conf * ax_s + (1.0 - ego_conf) * ai_gauge_field[0]
        ay_s = ego_conf * ay_s + (1.0 - ego_conf) * ai_gauge_field[1]

    mag = np.sqrt(ax_s ** 2 + ay_s ** 2) + 1e-6
    return np.stack([ax_s / mag, ay_s / mag], axis=0).astype(np.float32)


def orient_string_with_gauge(
    ctrl: np.ndarray,
    gauge_field: np.ndarray,
    grid: RoadGrid,
    right_hand_traffic: bool = True,
    lateral_rank_offset: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Fix the Z2 orientation of an open road string using the U(1) gauge field & traffic rules.

    Returns (oriented_control_points, direction_confidence).
    """
    ev = evaluate_bspline(ctrl, n_samples=24, closed=False)
    pts = ev["samples"]
    tng = ev["tangents"]
    gx = sample_field(gauge_field[0], pts, grid, cval=1.0)
    gy = sample_field(gauge_field[1], pts, grid, cval=0.0)
    dots = tng[:, 0] * gx + tng[:, 1] * gy
    mean_dot = float(np.mean(dots))

    # On opposing carriageway side (y > 4.5 m in RHT when gauge is weak), check traffic convention
    mean_y = float(pts[:, 1].mean())
    if abs(mean_dot) < 0.15 and right_hand_traffic and abs(lateral_rank_offset) > 0.5:
        mean_dot = -0.35 if mean_y > 4.5 else 0.35

    conf = float(np.clip(0.5 + 0.5 * abs(mean_dot), 0.5, 0.99))
    if mean_dot < 0.0:
        return ctrl[::-1].copy(), conf
    return ctrl.copy(), conf


def chan_paton_lane_quantization(
    spine_ctrl: np.ndarray,
    metric: RoadMetricField,
    nominal_lane_width: float = 3.5,
    max_lanes: int = 5,
    allow_unmarked_hypotheses: bool = True,
) -> list[dict]:
    """Quantize a drivable corridor spine into N parallel Chan-Paton lane strings between D-branes.

    For each sample along the corridor spine:
      1. Probes left and right perpendicular rays until hitting the non-drivable D-brane boundary.
      2. Measures direct lane-line marking peaks along the cross-section.
      3. Determines lane multiplicity N (observed from markings if present, or quantized via
         W(s) / nominal_lane_width when unmarked) and places N smooth repelling lane centerlines.
    """
    ev = evaluate_bspline(spine_ctrl, n_samples=40, closed=False)
    pts = ev["samples"]
    tng = ev["tangents"]
    nrm = np.stack([-tng[:, 1], tng[:, 0]], axis=-1)  # +left

    # Scan lateral profile [-14 m, +14 m] at 0.4 m increments
    offsets = np.linspace(-14.0, 14.0, 71)
    probe_xy = pts[:, None, :] + offsets[None, :, None] * nrm[:, None, :]  # (40, 71, 2)
    drv_prof = sample_field(metric.drivable_prob, probe_xy, metric.grid, cval=0.0)
    mrk_prof = sample_field(metric.marking_prob, probe_xy, metric.grid, cval=0.0)
    cov_prof = sample_field(metric.coverage, probe_xy, metric.grid, cval=0.0)

    mid_idx = len(offsets) // 2
    left_edges = np.zeros(len(pts), dtype=np.float64)
    right_edges = np.zeros(len(pts), dtype=np.float64)
    for i in range(len(pts)):
        # Walk right from spine (decreasing index)
        r_off = offsets[mid_idx]
        for j in range(mid_idx, -1, -1):
            if drv_prof[i, j] < 0.30:
                break
            r_off = offsets[j]
        # Walk left from spine (increasing index)
        l_off = offsets[mid_idx]
        for j in range(mid_idx, len(offsets)):
            if drv_prof[i, j] < 0.30:
                break
            l_off = offsets[j]
        right_edges[i] = min(r_off, -1.3)
        left_edges[i] = max(l_off, 1.3)

    # Smooth D-brane boundary envelopes along arc length
    widths = left_edges - right_edges
    med_width = float(np.median(widths))
    if med_width < 2.4:
        return []

    # Check direct lane marking evidence inside the corridor
    inside_mask = (offsets[None, :] > right_edges[:, None] + 0.6) & (offsets[None, :] < left_edges[:, None] - 0.6)
    marking_strength = float((mrk_prof * inside_mask).sum() / max(inside_mask.sum(), 1))
    # Count distinct persistent marking peaks in averaged cross-section
    mean_mrk_profile = (mrk_prof * inside_mask).mean(axis=0)
    peak_offsets = []
    for j in range(2, len(offsets) - 2):
        if (
            mean_mrk_profile[j] > 0.08
            and mean_mrk_profile[j] >= mean_mrk_profile[j - 1]
            and mean_mrk_profile[j] >= mean_mrk_profile[j + 1]
        ):
            if not peak_offsets or abs(offsets[j] - peak_offsets[-1]) >= 2.3:
                peak_offsets.append(offsets[j])

    n_from_width = int(np.clip(round(med_width / nominal_lane_width), 1, max_lanes))
    n_from_markings = len(peak_offsets) + 1 if len(peak_offsets) >= 1 else 0

    has_direct_markings = marking_strength > 0.022 or len(peak_offsets) >= 1
    if has_direct_markings and n_from_markings > 0:
        n_lanes = int(np.clip(n_from_markings, 1, max_lanes))
        # Clamp if width clearly contradicts spurious marking fragments
        if med_width / max(n_lanes, 1) < 2.3:
            n_lanes = n_from_width
    elif allow_unmarked_hypotheses:
        n_lanes = n_from_width
    else:
        n_lanes = 1

    # Compute lane centers via inter-string steric equilibrium (or exact marking intervals)
    lane_width = med_width / max(n_lanes, 1)
    lane_results: list[dict] = []

    # Also build left & right D-brane boundary splines
    left_pts = pts + left_edges[:, None] * nrm
    right_pts = pts + right_edges[:, None] * nrm
    left_ctrl = fit_polyakov_bspline(left_pts, n_ctrl=8, lam_willmore=0.10, lam_clothoid=0.03)
    right_ctrl = fit_polyakov_bspline(right_pts, n_ctrl=8, lam_willmore=0.10, lam_clothoid=0.03)

    for k in range(n_lanes):
        # Fractional position from right D-brane (0) to left D-brane (1)
        frac = (k + 0.5) / n_lanes
        lat_k = right_edges + frac * (left_edges - right_edges)
        # If explicit marking boundaries bracket this lane, snap toward their midpoint
        if has_direct_markings and len(peak_offsets) == n_lanes - 1:
            div_bounds = [float(np.median(right_edges))] + peak_offsets + [float(np.median(left_edges))]
            target_off = 0.5 * (div_bounds[k] + div_bounds[k + 1])
            lat_k = 0.55 * lat_k + 0.45 * target_off

        lane_pts = pts + lat_k[:, None] * nrm
        lane_ctrl = fit_polyakov_bspline(lane_pts, n_ctrl=8, lam_willmore=0.10, lam_clothoid=0.03)
        lane_cov = float(sample_field(metric.coverage, lane_pts, metric.grid, cval=0.0).mean())
        lane_drv = float(sample_field(metric.drivable_prob, lane_pts, metric.grid, cval=0.0).mean())

        # Direct marking support on left/right borders of this lane
        border_l = pts + (lat_k + 0.5 * lane_width)[:, None] * nrm
        border_r = pts + (lat_k - 0.5 * lane_width)[:, None] * nrm
        mrk_support = float(
            0.5
            * (
                sample_field(metric.marking_prob, border_l, metric.grid, cval=0.0).mean()
                + sample_field(metric.marking_prob, border_r, metric.grid, cval=0.0).mean()
            )
        )
        edge_support = float(
            0.5
            * (
                sample_field(metric.edge_prob, border_l, metric.grid, cval=0.0).mean()
                + sample_field(metric.edge_prob, border_r, metric.grid, cval=0.0).mean()
            )
        )

        # Imagination score: high when lane markings are absent or coverage is low
        obs_mark = np.clip(mrk_support * 8.0 + edge_support * 4.0, 0.0, 1.0)
        imagination = float(np.clip(1.0 - (0.65 * obs_mark + 0.35 * lane_cov), 0.0, 1.0))
        is_imagined = (mrk_support < 0.025 and n_lanes >= 1 and not has_direct_markings) or (lane_cov < 0.35)

        lane_results.append(
            {
                "control_points": lane_ctrl,
                "width": float(np.clip(lane_width, 2.5, 4.8)),
                "chan_paton_index": k,
                "chan_paton_multiplicity": n_lanes,
                "obs_confidence": float(np.clip(0.55 * lane_drv + 0.45 * lane_cov, 0.05, 0.99)),
                "imagination_score": imagination,
                "is_imagined": bool(is_imagined),
                "left_boundary_ctrl": left_ctrl if k == n_lanes - 1 else None,
                "right_boundary_ctrl": right_ctrl if k == 0 else None,
            }
        )

    return lane_results
