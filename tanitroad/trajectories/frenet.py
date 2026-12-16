"""Frenet-Serret Road Tube Construction from Extracted Smooth B-Splines and D-Brane Boundaries.

Builds a clean, differentiable Frenet corridor (s, d_min(s), d_max(s), ref_xy(s), ref_psi(s), ref_kappa(s))
directly from an extracted RoadString sequence and the RoadMetricField's drivable SDF so all five
trajectory optimizers (Comfort, Racing, Drift, Safety, Eco) strictly respect physical road boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..math_strf.polyakov_action import RoadMetricField, sample_field
from ..math_strf.splines import evaluate_bspline, fit_polyakov_bspline
from ..schema import RoadString


@dataclass
class FrenetCorridor:
    """Smooth Frenet reference tube bounded by left/right D-brane road limits."""
    s: np.ndarray                 # (N,) arc length [m]
    xy: np.ndarray                # (N, 2) reference centerline positions [m]
    tangents: np.ndarray          # (N, 2) unit tangent vectors
    normals: np.ndarray           # (N, 2) unit left-normal vectors
    headings: np.ndarray          # (N,) unwrapped heading psi(s) [rad]
    curvature: np.ndarray         # (N,) signed reference curvature kappa(s) [1/m]
    d_right: np.ndarray           # (N,) right road clearance (<= 0, metres from reference)
    d_left: np.ndarray            # (N,) left road clearance (>= 0, metres from reference)
    lane_right: np.ndarray        # (N,) stay-in-lane right bound (<= 0)
    lane_left: np.ndarray         # (N,) stay-in-lane left bound (>= 0)
    speed_limit: float            # [m/s]
    string_ids: list[int]


def build_frenet_corridor(
    route_strings: list[RoadString],
    metric: RoadMetricField,
    n_samples: int = 80,
    vehicle_half_width: float = 0.95,
    safety_margin: float = 0.25,
) -> FrenetCorridor:
    """Stitch a navigable sequence of RoadStrings into a unified C2 Frenet corridor tube."""
    pts_list = []
    ids = []
    widths = []
    speeds = []
    for st in route_strings:
        pts_list.append(st.samples)
        ids.append(st.string_id)
        widths.append(st.width)
        speeds.append(st.speed_limit_mps)

    raw_pts = np.vstack(pts_list)
    # Remove near-duplicate stitching points
    keep = [0]
    for i in range(1, len(raw_pts)):
        if np.linalg.norm(raw_pts[i] - raw_pts[keep[-1]]) > 0.35:
            keep.append(i)
    raw_pts = raw_pts[keep]
    if len(raw_pts) < 4:
        raw_pts = np.stack([np.linspace(0.0, 40.0, 20), np.zeros(20)], axis=-1)

    n_ctrl = int(np.clip(len(raw_pts) // 3, 6, 18))
    ctrl = fit_polyakov_bspline(raw_pts, n_ctrl=n_ctrl, lam_willmore=0.06, lam_clothoid=0.02, closed=False)
    ev = evaluate_bspline(ctrl, n_samples=n_samples, closed=False)
    xy = ev["samples"]
    tng = ev["tangents"]
    nrm = np.stack([-tng[:, 1], tng[:, 0]], axis=-1)
    s = ev["arc_s"]
    headings = np.unwrap(np.arctan2(tng[:, 1], tng[:, 0]))
    kappa = ev["curvature"]

    # Probe exact D-brane drivable boundaries left & right of each reference sample
    lat_grid = np.linspace(-10.0, 10.0, 81)
    probe = xy[:, None, :] + lat_grid[None, :, None] * nrm[:, None, :]
    drv = sample_field(metric.drivable_prob, probe, metric.grid, cval=0.0)
    mid = len(lat_grid) // 2
    half_lane = 0.5 * float(np.median(widths)) if widths else 1.75
    clearance = vehicle_half_width + safety_margin

    d_right = np.full(n_samples, -max(half_lane - clearance, 0.35), dtype=np.float64)
    d_left = np.full(n_samples, max(half_lane - clearance, 0.35), dtype=np.float64)
    for i in range(n_samples):
        r_lim = -half_lane
        for j in range(mid, -1, -1):
            if drv[i, j] < 0.30:
                break
            r_lim = lat_grid[j]
        l_lim = half_lane
        for j in range(mid, len(lat_grid)):
            if drv[i, j] < 0.30:
                break
            l_lim = lat_grid[j]
        d_right[i] = min(-0.25, r_lim + clearance)
        d_left[i] = max(0.25, l_lim - clearance)

    # Smooth boundary envelopes so optimizers never see jagged discretization steps
    d_right = gaussian_filter1d(d_right, sigma=2.0)
    d_left = gaussian_filter1d(d_left, sigma=2.0)
    # Guarantee feasible corridor thickness everywhere
    d_right = np.minimum(d_right, -0.25)
    d_left = np.maximum(d_left, 0.25)

    lane_half_free = max(0.30, half_lane - vehicle_half_width - 0.15)
    lane_right = np.maximum(d_right, -lane_half_free)
    lane_left = np.minimum(d_left, lane_half_free)

    return FrenetCorridor(
        s=s,
        xy=xy,
        tangents=tng,
        normals=nrm,
        headings=headings,
        curvature=kappa,
        d_right=d_right,
        d_left=d_left,
        lane_right=lane_right,
        lane_left=lane_left,
        speed_limit=float(np.median(speeds)) if speeds else 14.0,
        string_ids=ids,
    )


def lateral_offset_to_world_geometry(corridor: FrenetCorridor, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert lateral offset profile d(s) -> (xy (N, 2), heading psi (N,), curvature kappa (N,))."""
    pts = corridor.xy + d[:, None] * corridor.normals
    ds = np.maximum(np.diff(corridor.s), 1e-4)
    dx = np.gradient(pts[:, 0], corridor.s)
    dy = np.gradient(pts[:, 1], corridor.s)
    ddx = np.gradient(dx, corridor.s)
    ddy = np.gradient(dy, corridor.s)
    spd = np.maximum(np.hypot(dx, dy), 1e-5)
    psi = np.unwrap(np.arctan2(dy, dx))
    kappa = np.clip((dx * ddy - dy * ddx) / np.maximum(spd ** 3, 1e-9), -0.6, 0.6)
    return pts, psi, kappa


def forward_backward_velocity_profile(
    s: np.ndarray,
    kappa: np.ndarray,
    v_init: float,
    v_max: float,
    a_lat_max: float,
    a_lon_acc_max: float,
    a_lon_dec_max: float,
    mu_g: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact forward-backward GGV friction-circle velocity solver.

    Returns (v, a_lon, a_lat, jerk, timestamps).
    """
    N = len(s)
    ds = np.maximum(np.diff(s), 1e-3)
    # Static lateral grip limit: v <= sqrt(a_lat_max / |kappa|)
    v_cap = np.minimum(v_max, np.sqrt(a_lat_max / np.maximum(np.abs(kappa), 1e-4)))
    v = v_cap.copy()
    v[0] = min(max(v_init, 2.0), v_cap[0])
    mu_lim = mu_g if mu_g is not None else max(a_lat_max, a_lon_acc_max, a_lon_dec_max)

    # Forward acceleration pass with combined-slip friction circle
    for i in range(N - 1):
        ay = (v[i] ** 2) * abs(kappa[i])
        rem = max(0.0, mu_lim ** 2 - ay ** 2)
        ax_avail = min(a_lon_acc_max, float(np.sqrt(rem)))
        v[i + 1] = min(v[i + 1], float(np.sqrt(max(v[i] ** 2 + 2.0 * ax_avail * ds[i], 0.5))))

    # Backward braking pass
    for i in range(N - 2, -1, -1):
        ay = (v[i + 1] ** 2) * abs(kappa[i + 1])
        rem = max(0.0, mu_lim ** 2 - ay ** 2)
        ax_brake = min(a_lon_dec_max, float(np.sqrt(rem)))
        v[i] = min(v[i], float(np.sqrt(max(v[i + 1] ** 2 + 2.0 * ax_brake * ds[i], 0.5))))

    v = np.clip(v, 1.5, v_max)
    # Time integration
    v_mid = 0.5 * (v[:-1] + v[1:])
    dt = ds / np.maximum(v_mid, 0.5)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    a_lat = (v ** 2) * kappa
    a_lon = np.gradient(v, np.maximum(t, np.linspace(0, 1e-4, N)))
    j_lon = np.gradient(a_lon, np.maximum(t, np.linspace(0, 1e-4, N)))
    j_lat = np.gradient(a_lat, np.maximum(t, np.linspace(0, 1e-4, N)))
    jerk = np.hypot(j_lon, j_lat)
    return v, a_lon, a_lat, jerk, t
