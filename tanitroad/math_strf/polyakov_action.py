"""Generalized Polyakov-Willmore String Action and Riemannian Map Metric Field.

Models each road lane / boundary as a 1D bosonic string gamma(sigma) embedded in the
BEV road spacetime equipped with an effective Riemannian metric induced by the calibrated
TanitMapping `blend_v2` probability field P(x, y) and observability cov(x, y):

    S[gamma] = integral [ T_str * V_map(gamma(s)) + (alpha'/2) kappa(s)^2 + (beta'/2) (dkappa/ds)^2 ] ds

Minimizing S[gamma] simultaneously:
  1. Locks observed road strings onto low-potential valleys (drivable medial axes / marking lines).
  2. Enforces hard D-brane repulsion from non-drivable edges and sidewalks/verges.
  3. Geodesically extrapolates smooth C2/G2 curves across occluded or unmarked regions
     ("string imagination") when local observation tension drops.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from ..tanit_bridge.grid import (
    CLS_ARROW_TEXT,
    CLS_CROSSWALK,
    CLS_DRIVABLE,
    CLS_EDGE,
    CLS_HATCHED,
    CLS_LANE_LINE,
    CLS_SEEN_NONE,
    CLS_SIDEWALK,
    RoadGrid,
)
from .splines import evaluate_bspline, fit_polyakov_bspline


@dataclass
class PolyakovConfig:
    tension: float = 1.0          # T_str: data-fidelity coupling to map potential V_map
    alpha_willmore: float = 12.0  # alpha': extrinsic curvature (bending rigidity) weight
    beta_clothoid: float = 35.0   # beta': Euler-spiral smoothness (dkappa/ds)^2 weight
    dbrane_barrier: float = 8.0   # Repulsion wall for non-drivable edge / sidewalk D-branes
    gibbs_temp: float = 4.5       # Effective temperature T_eff for Path Integral Gibbs weights


@dataclass
class RoadMetricField:
    """Effective Riemannian metric & potential fields lifted from a TanitMapping BEV map."""
    grid: RoadGrid
    drivable_prob: np.ndarray     # (H, W) combined paved road surface probability
    non_drivable_prob: np.ndarray # (H, W) edge + sidewalk + hatched barrier probability
    marking_prob: np.ndarray      # (H, W) lane-line probability
    edge_prob: np.ndarray         # (H, W) non-drivable-edge D-brane probability
    crosswalk_prob: np.ndarray    # (H, W)
    arrow_prob: np.ndarray        # (H, W)
    hatched_prob: np.ndarray      # (H, W)
    coverage: np.ndarray          # (H, W) observability in [0, 1]
    entropy: np.ndarray           # (H, W) normalized Shannon entropy in [0, 1]
    drivable_sdf: np.ndarray      # (H, W) signed distance [m] inside drivable (>0 inside, <0 outside)
    dbrane_sdf: np.ndarray        # (H, W) distance [m] to nearest non-drivable edge D-brane
    centerline_potential: np.ndarray  # (H, W) V_map(x, y) for lane centerlines (lower = better)
    boundary_potential: np.ndarray    # (H, W) V_edge(x, y) for D-brane boundaries (lower = better)
    conformal_metric: np.ndarray      # (H, W) conformal factor Omega(x, y) of G_uv = Omega * I


def build_road_metric_field(
    probs: np.ndarray,
    cov: np.ndarray | None,
    grid: RoadGrid,
    ai_drivable_boost: np.ndarray | None = None,
    ai_centerline_boost: np.ndarray | None = None,
) -> RoadMetricField:
    """Lift a calibrated TanitMapping (8, H, W) probability raster into a RoadMetricField."""
    p = np.clip(np.asarray(probs, dtype=np.float32), 1e-6, 1.0)
    p = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-6)
    H, W = p.shape[1], p.shape[2]

    if cov is None:
        cov_arr = (1.0 - p[CLS_SEEN_NONE]).clip(0.0, 1.0)
    else:
        cov_arr = np.clip(np.asarray(cov, dtype=np.float32), 0.0, 1.0)

    # Normalized Shannon entropy H(p) / log(8)
    ent = -(p * np.log(p)).sum(axis=0) / np.log(float(p.shape[0]))
    ent = np.clip(ent, 0.0, 1.0)

    drv = p[CLS_DRIVABLE] + p[CLS_LANE_LINE] + p[CLS_CROSSWALK] + p[CLS_ARROW_TEXT]
    if ai_drivable_boost is not None:
        # Precision-weighted boost in occluded / low-coverage zones
        w_ai = np.clip(1.0 - cov_arr, 0.15, 0.85)
        drv = np.clip((1.0 - w_ai) * drv + w_ai * ai_drivable_boost, 0.0, 1.0)

    edge = p[CLS_EDGE]
    sw = p[CLS_SIDEWALK]
    hatched = p[CLS_HATCHED]
    marking = p[CLS_LANE_LINE]
    crosswalk = p[CLS_CROSSWALK]
    arrow = p[CLS_ARROW_TEXT]
    non_drv = np.clip(edge + sw + 0.7 * hatched, 0.0, 1.0)

    # Signed distance field inside drivable manifold (metres)
    drv_mask = drv > 0.38
    dist_in = distance_transform_edt(drv_mask) * grid.res
    dist_out = distance_transform_edt(~drv_mask) * grid.res
    drivable_sdf = (dist_in - dist_out).astype(np.float32)

    # Distance to nearest D-brane barrier (curb / non-drivable boundary)
    barrier_mask = (edge > 0.22) | (sw > 0.45) | (~drv_mask)
    dbrane_sdf = (distance_transform_edt(~barrier_mask) * grid.res).astype(np.float32)

    # Lane centerline potential V_map:
    # Low inside drivable space away from markings & edges; high on lane markings & outside road.
    marking_smooth = gaussian_filter(marking, sigma=max(0.8, 0.35 / grid.res))
    edge_smooth = gaussian_filter(non_drv, sigma=max(0.8, 0.4 / grid.res))
    # Prefer being at least 1.4 m from D-brane edge and away from painted lane dividers
    clearance_cost = np.exp(-np.maximum(dbrane_sdf, 0.0) / 1.1)
    outside_penalty = np.maximum(-drivable_sdf, 0.0) * 2.5
    v_center = (
        outside_penalty
        + 1.8 * edge_smooth
        + 1.1 * marking_smooth
        + 0.85 * clearance_cost
        + 0.25 * ent
    )
    if ai_centerline_boost is not None:
        v_center = v_center - 1.25 * np.clip(ai_centerline_boost, 0.0, 1.0)
    v_center = gaussian_filter(v_center.astype(np.float32), sigma=0.75)

    # Boundary potential V_edge: minimal along D-brane (drivable_sdf == 0 & high edge_prob)
    v_edge = np.abs(drivable_sdf) + 1.2 * (1.0 - np.clip(edge * 2.5 + (np.abs(drivable_sdf) < grid.res * 1.5), 0.0, 1.0))
    v_edge = gaussian_filter(v_edge.astype(np.float32), sigma=0.75)

    # Conformal metric factor Omega(x, y): higher where observation confidence is strong
    conformal = np.clip(0.25 + 0.75 * cov_arr * (1.0 - 0.5 * ent), 0.1, 1.0).astype(np.float32)

    return RoadMetricField(
        grid=grid,
        drivable_prob=drv.astype(np.float32),
        non_drivable_prob=non_drv.astype(np.float32),
        marking_prob=marking.astype(np.float32),
        edge_prob=edge.astype(np.float32),
        crosswalk_prob=crosswalk.astype(np.float32),
        arrow_prob=arrow.astype(np.float32),
        hatched_prob=hatched.astype(np.float32),
        coverage=cov_arr.astype(np.float32),
        entropy=ent.astype(np.float32),
        drivable_sdf=drivable_sdf,
        dbrane_sdf=dbrane_sdf,
        centerline_potential=v_center,
        boundary_potential=v_edge,
        conformal_metric=conformal,
    )


def sample_field(field: np.ndarray, xy: np.ndarray, grid: RoadGrid, cval: float = 0.0) -> np.ndarray:
    """Bilinearly sample a 2D BEV scalar field at ego (x, y) points."""
    rc = grid.xy_to_rc(xy)
    coords = np.vstack([rc[..., 0].ravel(), rc[..., 1].ravel()])
    vals = map_coordinates(field.astype(np.float64), coords, order=1, mode="constant", cval=cval)
    return vals.reshape(xy.shape[:-1])


def compute_polyakov_action(
    control_points: np.ndarray,
    metric: RoadMetricField,
    cfg: PolyakovConfig = PolyakovConfig(),
    closed: bool = False,
    is_boundary: bool = False,
    n_samples: int = 48,
) -> dict[str, float]:
    """Compute the exact Generalized Polyakov-Willmore String Action S[gamma] and breakdown."""
    ev = evaluate_bspline(control_points, n_samples=n_samples, closed=closed)
    pts = ev["samples"]
    kappa = ev["curvature"]
    dk_ds = ev["dkappa_ds"]
    L = float(ev["arc_length"])
    if L < 1e-4:
        return {
            "total_action": 1e3,
            "tension_term": 1e3,
            "willmore_term": 0.0,
            "clothoid_term": 0.0,
            "dbrane_term": 0.0,
            "obs_confidence": 0.0,
            "mean_potential": 5.0,
        }

    ds = L / max(n_samples - 1, 1)
    pot_field = metric.boundary_potential if is_boundary else metric.centerline_potential
    v_vals = sample_field(pot_field, pts, metric.grid, cval=2.5)
    omega = sample_field(metric.conformal_metric, pts, metric.grid, cval=0.15)
    cov_vals = sample_field(metric.coverage, pts, metric.grid, cval=0.0)
    sdf_vals = sample_field(metric.drivable_sdf, pts, metric.grid, cval=-2.0)

    # Effective tension adapts to observation conformal factor Omega(x, y)
    tension_term = float(cfg.tension * np.sum(omega * v_vals) * ds)
    willmore_term = float(0.5 * cfg.alpha_willmore * np.sum(kappa ** 2) * ds)
    clothoid_term = float(0.5 * cfg.beta_clothoid * np.sum(dk_ds ** 2) * ds)
    if is_boundary:
        dbrane_term = 0.0
    else:
        outside = np.maximum(-sdf_vals, 0.0)
        dbrane_term = float(cfg.dbrane_barrier * np.sum(outside ** 2) * ds)

    # Length-normalized mean action density prevents bias against longer valid road corridors
    norm_L = max(L, 5.0)
    total = (tension_term + willmore_term + clothoid_term + dbrane_term) / norm_L

    return {
        "total_action": total,
        "tension_term": tension_term / norm_L,
        "willmore_term": willmore_term / norm_L,
        "clothoid_term": clothoid_term / norm_L,
        "dbrane_term": dbrane_term / norm_L,
        "obs_confidence": float(np.clip(cov_vals.mean(), 0.0, 1.0)),
        "mean_potential": float(v_vals.mean()),
    }


def relax_string_polyakov(
    control_points: np.ndarray,
    metric: RoadMetricField,
    cfg: PolyakovConfig = PolyakovConfig(),
    closed: bool = False,
    is_boundary: bool = False,
    n_iters: int = 8,
    step_size: float = 0.18,
    lock_endpoints: bool = True,
) -> np.ndarray:
    """Variational gradient relaxation of a string's B-spline control points under Polyakov-Willmore action.

    Moves interior points down the map potential gradient while preserving smoothness via
    Polyakov B-spline re-projection at every step (guaranteed C2/G2 output).
    """
    ctrl = np.asarray(control_points, dtype=np.float64).copy()
    if ctrl.shape[0] < 3:
        return ctrl

    pot = metric.boundary_potential if is_boundary else metric.centerline_potential
    # Precompute spatial potential gradient in metres (dV/dx, dV/dy)
    gx, gy = np.gradient(pot.astype(np.float64), metric.grid.res)
    n_ctrl = ctrl.shape[0]
    p0_orig, p1_orig = ctrl[0].copy(), ctrl[-1].copy()

    for _ in range(n_iters):
        ev = evaluate_bspline(ctrl, n_samples=max(32, n_ctrl * 4), closed=closed)
        pts = ev["samples"]
        tng = ev["tangents"]
        # Normal vector (left of tangent) so we relax laterally without shrinking arc length!
        nrm = np.stack([-tng[:, 1], tng[:, 0]], axis=-1)

        dv_dx = sample_field(gx, pts, metric.grid, cval=0.0)
        dv_dy = sample_field(gy, pts, metric.grid, cval=0.0)
        omega = sample_field(metric.conformal_metric, pts, metric.grid, cval=0.15)
        grad_n = dv_dx * nrm[:, 0] + dv_dy * nrm[:, 1]
        # Damped lateral descent step clamped to 0.35 m/iter for unconditional stability
        shift = -np.clip(step_size * omega * grad_n, -0.35, 0.35)
        if not closed and lock_endpoints:
            taper = np.sin(np.linspace(0.0, np.pi, len(pts))) ** 0.7
            shift = shift * taper
        pts_new = pts + shift[:, None] * nrm
        ctrl = fit_polyakov_bspline(
            pts_new,
            n_ctrl=n_ctrl,
            weights=0.4 + 0.6 * omega,
            lam_willmore=0.08 * (cfg.alpha_willmore / 12.0),
            lam_clothoid=0.025 * (cfg.beta_clothoid / 35.0),
            closed=closed,
        )
        if not closed and lock_endpoints:
            ctrl[0] = p0_orig
            ctrl[-1] = p1_orig

    return ctrl


def gibbs_hypothesis_weights(actions: list[float], temperature: float = 4.5) -> np.ndarray:
    """Compute normalized String Path Integral Gibbs weights w_k = exp(-S_k / T) / Z."""
    a = np.asarray(actions, dtype=np.float64)
    if len(a) == 0:
        return np.array([], dtype=np.float64)
    scaled = -(a - a.min()) / max(temperature, 1e-3)
    ex = np.exp(np.clip(scaled, -40.0, 0.0))
    return ex / np.maximum(ex.sum(), 1e-12)
