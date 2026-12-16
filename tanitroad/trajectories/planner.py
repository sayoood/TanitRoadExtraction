"""Unified 5-Mode Variational Trajectory Suite on the Extracted Road Manifold.

Given a WorldsheetHypothesis (strings + nav_links) and the RoadMetricField, selects the
primary navigable ego corridor (extending forward through successors / roundabouts / intersections)
and solves all five physically-grounded trajectory hypotheses:
  1. `comfort` : ISO 2631 minimum-jerk / minimum-snap passenger comfort trajectory
  2. `racing`  : Heilmeier 2020 iterative QP minimum-curvature ideal racing line + GGV friction circle
  3. `drift`   : Hindiyeh-Gerdes Pacejka nonlinear dynamic counter-steer drift equilibrium trajectory
  4. `safety`  : Maximum D-brane clearance defensive medial trajectory with sight-distance speed cap
  5. `eco`     : Minimum propulsion energy (aero + rolling + inertial work) trajectory
"""
from __future__ import annotations

import numpy as np

from ..math_strf.polyakov_action import RoadMetricField
from ..schema import NavLink, NavLinkKind, RoadString, StringKind, TrajectoryHypothesis
from .comfort import solve_comfort_trajectory
from .drift import solve_drift_trajectory
from .frenet import (
    FrenetCorridor,
    build_frenet_corridor,
    forward_backward_velocity_profile,
    lateral_offset_to_world_geometry,
)
from .racing import solve_racing_trajectory


def _select_ego_route(strings: list[RoadString], nav_links: list[NavLink], max_hops: int = 4) -> list[RoadString]:
    """Select the primary forward-navigable sequence of lane strings starting nearest ego (0, 0)."""
    lanes = [
        s
        for s in strings
        if s.kind in (StringKind.CENTERLINE_OBSERVED, StringKind.CENTERLINE_IMAGINED, StringKind.ROUNDABOUT_RING)
        and s.arc_length >= 4.0
    ]
    if not lanes:
        return []

    # Score candidate starting lane by proximity to ego (0, 0) and alignment with +x heading
    def ego_score(st: RoadString) -> float:
        dists = np.linalg.norm(st.samples, axis=-1)
        idx = int(np.argmin(dists))
        d0 = float(dists[idx])
        t_align = float(st.tangents[idx, 0])  # cos(angle with +x)
        # Prefer lanes that actually reach ahead of ego (x > 5 m)
        ahead_bonus = 0.0 if st.samples[:, 0].max() > 5.0 else 15.0
        return d0 + 4.5 * (1.0 - max(t_align, -0.5)) + ahead_bonus

    start = min(lanes, key=ego_score)
    by_id = {s.string_id: s for s in lanes}
    route = [start]
    visited = {start.string_id}

    for _ in range(max_hops):
        cur = route[-1]
        cands = [
            lk
            for lk in nav_links
            if lk.src_id == cur.string_id
            and lk.dst_id in by_id
            and lk.dst_id not in visited
            and lk.kind not in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
        ]
        if not cands:
            break
        # Prefer high-confidence forward continuation (or roundabout entry -> circulation -> exit)
        best = max(cands, key=lambda lk: lk.confidence - 0.15 * abs(lk.turning_angle_rad))
        nxt = by_id[best.dst_id]
        route.append(nxt)
        visited.add(nxt.string_id)
        if sum(s.arc_length for s in route) > 95.0:
            break
    return route


def _solve_safety_trajectory(corridor: FrenetCorridor, ego_v: float, wheelbase: float = 2.85) -> TrajectoryHypothesis:
    """Maximum-clearance defensive medial trajectory staying maximally far from both D-brane walls."""
    N = len(corridor.s)
    # Optimal medial center of free-space tube [d_right, d_left]
    d_mid = 0.5 * (corridor.d_right + corridor.d_left)
    from scipy.ndimage import gaussian_filter1d

    d_opt = np.clip(gaussian_filter1d(d_mid, sigma=3.0), corridor.d_right, corridor.d_left)
    pts, psi, kappa = lateral_offset_to_world_geometry(corridor, d_opt)
    v_cap = min(corridor.speed_limit * 0.82, 13.5)
    v, a_lon, a_lat, jerk, t = forward_backward_velocity_profile(
        corridor.s, kappa, v_init=min(max(ego_v, 2.0), v_cap), v_max=v_cap,
        a_lat_max=1.35, a_lon_acc_max=1.1, a_lon_dec_max=2.2, mu_g=2.4,
    )
    clearance = np.minimum(corridor.d_left - d_opt, d_opt - corridor.d_right)
    return TrajectoryHypothesis(
        mode="safety",
        points=pts,
        headings=psi,
        path_tangents=psi,
        slip_angles=np.zeros(N),
        velocities=v,
        curvatures=kappa,
        steering_angles=np.arctan(wheelbase * kappa),
        lat_accel=a_lat,
        lon_accel=a_lon,
        jerk=jerk,
        timestamps=t,
        target_string_ids=list(corridor.string_ids),
        feasibility_score=1.0,
        objective_value=float(clearance.min()),
        metrics={
            "min_wall_clearance_m": float(clearance.min()),
            "mean_wall_clearance_m": float(clearance.mean()),
            "max_lat_accel_mps2": float(np.max(np.abs(a_lat))),
            "travel_time_s": float(t[-1]),
            "mean_speed_mps": float(v.mean()),
        },
    )


def _solve_eco_trajectory(corridor: FrenetCorridor, ego_v: float, wheelbase: float = 2.85) -> TrajectoryHypothesis:
    """Minimum propulsion energy trajectory minimizing aerodynamic drag + rolling + inertial work."""
    N = len(corridor.s)
    # Gentle curvature shaving inside lane to preserve momentum without braking
    ds = float(np.mean(np.diff(corridor.s))) if N > 1 else 0.5
    D2 = np.zeros((N - 2, N))
    for i in range(N - 2):
        D2[i, i : i + 3] = [1.0, -2.0, 1.0]
    D2 /= max(ds ** 2, 1e-4)
    d_opt = np.linalg.solve(0.35 * np.eye(N) + 8.0 * (D2.T @ D2), -8.0 * (D2.T @ corridor.curvature[1:-1]))
    d_opt = np.clip(d_opt, corridor.lane_right, corridor.lane_left)
    pts, psi, kappa = lateral_offset_to_world_geometry(corridor, d_opt)

    # Eco optimal cruising band (~11..13 m/s minimizes aero + aux power per km)
    v_eco = min(corridor.speed_limit * 0.90, 12.8)
    v, a_lon, a_lat, jerk, t = forward_backward_velocity_profile(
        corridor.s, kappa, v_init=min(max(ego_v, 3.0), v_eco), v_max=v_eco,
        a_lat_max=2.1, a_lon_acc_max=0.95, a_lon_dec_max=1.2, mu_g=2.3,
    )
    # Compute physical traction energy [kJ] (m=1520 kg, Crr=0.011, 0.5*rho*CdA=0.38)
    m, crr, aero = 1520.0, 0.011, 0.38
    F_trac = np.maximum(0.0, m * a_lon + m * 9.81 * crr + aero * (v ** 2))
    dt = np.diff(t, prepend=t[0])
    energy_kj = float(np.sum(F_trac * v * dt) / 1000.0)
    dist_km = max(float(corridor.s[-1]) / 1000.0, 1e-4)

    return TrajectoryHypothesis(
        mode="eco",
        points=pts,
        headings=psi,
        path_tangents=psi,
        slip_angles=np.zeros(N),
        velocities=v,
        curvatures=kappa,
        steering_angles=np.arctan(wheelbase * kappa),
        lat_accel=a_lat,
        lon_accel=a_lon,
        jerk=jerk,
        timestamps=t,
        target_string_ids=list(corridor.string_ids),
        feasibility_score=1.0,
        objective_value=energy_kj / dist_km,
        metrics={
            "energy_kj": energy_kj,
            "wh_per_km": float((energy_kj / 3.6) / dist_km),
            "travel_time_s": float(t[-1]),
            "mean_speed_mps": float(v.mean()),
        },
    )


def plan_trajectory_suite(
    strings: list[RoadString],
    nav_links: list[NavLink],
    metric: RoadMetricField,
    ego_v: float = 10.5,
) -> dict[str, TrajectoryHypothesis]:
    """Generate all 5 physically-grounded trajectory hypotheses on the extracted road manifold."""
    route = _select_ego_route(strings, nav_links)
    if not route:
        return {}
    corridor = build_frenet_corridor(route, metric, n_samples=72)
    return {
        "comfort": solve_comfort_trajectory(corridor, ego_v=ego_v),
        "racing": solve_racing_trajectory(corridor, ego_v=ego_v),
        "drift": solve_drift_trajectory(corridor, ego_v=ego_v),
        "safety": _solve_safety_trajectory(corridor, ego_v=ego_v),
        "eco": _solve_eco_trajectory(corridor, ego_v=ego_v),
    }
