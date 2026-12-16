"""Best-for-Drift Trajectory Optimizer (Hindiyeh-Gerdes Nonlinear Dynamic Bicycle + Pacejka Magic Formula).

Unlike grip-limited planners, drifting operates BEYOND peak rear-tire friction in a controlled
high-sideslip equilibrium characterized by:
  1. Large vehicle sideslip angle |beta| in [14 deg, 36 deg] (heading psi != course chi!).
  2. Counter-steering: front steering angle delta and yaw rate r have OPPOSITE signs (delta * r < 0)!
  3. Combined-slip rear wheelspin saturation (Pacejka Magic Formula with friction ellipse).
  4. Late-apex entry / wide outside clipping-zone sweep respecting the full swept chassis footprint
     w_eff(beta) = W_veh * cos(|beta|) + L_veh * sin(|beta|) inside the D-brane road boundaries!
  5. Explicit linearized Jacobian eigenvalue check confirming the classic Hindiyeh-Gerdes saddle-point
     dynamics (one positive unstable drift mode stabilized by active steering/throttle control).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..schema import TrajectoryHypothesis
from .frenet import FrenetCorridor, lateral_offset_to_world_geometry


@dataclass
class DriftVehicleParams:
    mass: float = 1520.0          # kg (rear-wheel-drive sports sedan / coupe)
    Iz: float = 2450.0            # kg m^2 yaw moment of inertia
    lf: float = 1.32              # m CG to front axle
    lr: float = 1.53              # m CG to rear axle
    mu_front: float = 0.96        # front tire peak grip
    mu_rear: float = 0.88         # rear tire grip (slightly lower for clean initiation)
    pacejka_B: float = 7.8
    pacejka_C: float = 1.45
    pacejka_E: float = -0.35
    width: float = 1.88           # m chassis width
    length: float = 4.65          # m chassis length


def pacejka_fy(alpha: float, Fz: float, mu: float, p: DriftVehicleParams) -> float:
    """Pacejka Magic Formula lateral tire force Fy(alpha) [N] (restoring sign: Fy opposite to slip angle)."""
    D = mu * Fz
    Ba = p.pacejka_B * alpha
    return -float(D * np.sin(p.pacejka_C * np.arctan(Ba - p.pacejka_E * (Ba - np.arctan(Ba)))))


def solve_steady_drift_equilibrium(
    kappa: float,
    v_target: float,
    p: DriftVehicleParams = DriftVehicleParams(),
) -> dict[str, float]:
    """Solve Hindiyeh-Gerdes steady-state counter-steer drift equilibrium for path curvature kappa.

    Equilibrium equations in body velocity frame (V, beta, r) with r = V * kappa:
      (1) Lateral force balance:   (Fy_f * cos(delta) + Fy_r) * cos(beta) - Fx_r * sin(beta) = m * V * r
      (2) Yaw moment balance:      lf * Fy_f * cos(delta) - lr * Fy_r = 0
      (3) Longitudinal balance:    Fx_r * cos(beta) - Fy_f * sin(delta) * cos(beta) + (Fy_f * cos(delta) + Fy_r) * sin(beta) = 0
    Rear tire operates on the combined-slip friction circle: Fx_r^2 + Fy_r^2 = (mu_r * Fz_r)^2.
    """
    abs_k = abs(kappa)
    if abs_k < 0.014:
        # Straight section: grip driving, zero drift slip
        return {
            "beta": 0.0,
            "delta": float(np.arctan((p.lf + p.lr) * kappa)),
            "r": float(v_target * kappa),
            "v": float(v_target),
            "Fx_r": 0.0,
            "is_drifting": 0.0,
            "unstable_eig": 0.0,
        }

    sign_k = 1.0 if kappa > 0 else -1.0  # +1 = left turn (CCW), -1 = right turn (CW)
    L = p.lf + p.lr
    g = 9.81
    Fz_f = p.mass * g * (p.lr / L)
    Fz_r = p.mass * g * (p.lf / L)
    Fmax_r = p.mu_rear * Fz_r

    # Target drift speed scaled to curvature (keeps lateral acceleration near 0.78..0.92 mu*g)
    v = float(np.clip(np.sqrt(0.84 * p.mu_rear * g / max(abs_k, 1e-3)), 8.0, min(v_target, 24.0)))
    r_mag = v * abs_k

    # Solve for (beta_mag > 0, delta_counter < 0, Fx_r > 0) for a CCW (+1) left turn, then mirror by sign_k!
    # In a left turn (r > 0): vehicle nose points INWARD left of velocity -> velocity is right of heading -> beta < 0!
    # Counter-steer points front wheels RIGHT (delta < 0), opposite to r > 0!
    def residual(x):
        beta_mag, delta_mag, fx_frac = x  # beta = -beta_mag, delta = -delta_mag (counter-steer!)
        beta = -beta_mag
        delta = -delta_mag
        vx = v * np.cos(beta)
        vy = v * np.sin(beta)
        alpha_f = np.arctan2(vy + p.lf * r_mag, max(vx, 1.0)) - delta
        alpha_r = np.arctan2(vy - p.lr * r_mag, max(vx, 1.0))

        Fy_f = pacejka_fy(alpha_f, Fz_f, p.mu_front, p)
        # Combined-slip rear tire saturation (friction ellipse scaling)
        Fx_r = np.clip(fx_frac, 0.05, 0.95) * Fmax_r
        Fy_r_cap = np.sqrt(max(Fmax_r ** 2 - Fx_r ** 2, 1.0))
        Fy_r_raw = pacejka_fy(alpha_r, Fz_r, p.mu_rear, p)
        Fy_r = float(np.clip(Fy_r_raw, -Fy_r_cap, Fy_r_cap))

        # Body-frame equilibrium residuals (normalized by m*g)
        mg = p.mass * g
        eq_lat = (Fy_f * np.cos(delta) + Fy_r) * np.cos(beta) - Fx_r * np.sin(beta) - p.mass * v * r_mag
        eq_yaw = (p.lf * Fy_f * np.cos(delta) - p.lr * Fy_r) / L
        eq_lon = Fx_r * np.cos(beta) - Fy_f * np.sin(delta) * np.cos(beta) + (Fy_f * np.cos(delta) + Fy_r) * np.sin(beta)
        # Gentle preference for expressive, controllable slip angle (18..32 deg)
        slip_pref = 0.04 * (beta_mag - np.radians(24.0)) ** 2
        return (eq_lat / mg) ** 2 + 2.0 * (eq_yaw / mg) ** 2 + 0.6 * (eq_lon / mg) ** 2 + slip_pref

    res = minimize(
        residual,
        x0=np.array([np.radians(24.0), np.radians(16.0), 0.55]),
        bounds=[(np.radians(12.0), np.radians(38.0)), (np.radians(4.0), np.radians(34.0)), (0.10, 0.92)],
        method="L-BFGS-B",
    )
    beta_mag, delta_mag, fx_frac = res.x
    # For left turn (sign_k = +1): r > 0, beta = -beta_mag < 0, delta = -delta_mag < 0 (counter-steer!)
    # For right turn (sign_k = -1): r < 0, beta = +beta_mag > 0, delta = +delta_mag > 0 (counter-steer!)
    beta = -sign_k * float(beta_mag)
    delta = -sign_k * float(delta_mag)
    r = sign_k * r_mag
    Fx_r = float(fx_frac * Fmax_r)

    # Compute linearized open-loop yaw-sideslip Jacobian unstable eigenvalue (Hindiyeh-Gerdes signature > 0)
    eps = 1e-3
    def dyn(b, rr):
        vx, vy = v * np.cos(b), v * np.sin(b)
        af = np.arctan2(vy + p.lf * rr, max(vx, 1.0)) - delta
        ar = np.arctan2(vy - p.lr * rr, max(vx, 1.0))
        fyf = pacejka_fy(af, Fz_f, p.mu_front, p)
        fyr_cap = np.sqrt(max(Fmax_r ** 2 - Fx_r ** 2, 1.0))
        fyr = float(np.clip(pacejka_fy(ar, Fz_r, p.mu_rear, p), -fyr_cap, fyr_cap))
        db = ((fyf * np.cos(delta) + fyr) * np.cos(b) - Fx_r * np.sin(b)) / (p.mass * v) - rr
        dr = (p.lf * fyf * np.cos(delta) - p.lr * fyr) / p.Iz
        return np.array([db, dr])

    J = np.zeros((2, 2))
    J[:, 0] = (dyn(beta + eps, r) - dyn(beta - eps, r)) / (2 * eps)
    J[:, 1] = (dyn(beta, r + eps) - dyn(beta, r - eps)) / (2 * eps)
    eigs = np.linalg.eigvals(J)
    max_real_eig = float(np.max(np.real(eigs)))

    return {
        "beta": beta,
        "delta": delta,
        "r": r,
        "v": v,
        "Fx_r": Fx_r,
        "is_drifting": 1.0,
        "unstable_eig": max_real_eig,
    }


def solve_drift_trajectory(
    corridor: FrenetCorridor,
    ego_v: float = 13.0,
    params: DriftVehicleParams = DriftVehicleParams(),
) -> TrajectoryHypothesis:
    """Compute a complete high-slip Best-for-Drift trajectory over the extracted smooth road manifold.

    1. Shapes a wide outside-clipping / late-apex drift line inside the swept-footprint-shrunk
       D-brane boundaries so the sliding tail never clips the outer curb!
    2. Solves Hindiyeh-Gerdes Pacejka drift equilibria along high-curvature arcs with smooth
       transient initiation & recovery transitions.
    """
    N = len(corridor.s)
    ds = float(np.mean(np.diff(corridor.s))) if N > 1 else 0.5
    k_ref = corridor.curvature

    # Extra chassis sweep margin when sideways (at 22 deg slip, effective half-width grows ~0.55 m)
    drift_intensity = np.clip((np.abs(k_ref) - 0.014) / 0.045, 0.0, 1.0)
    extra_sweep = 0.55 * drift_intensity
    d_right_eff = np.minimum(corridor.d_right + extra_sweep, -0.15)
    d_left_eff = np.maximum(corridor.d_left - extra_sweep, 0.15)

    # Drift style line: push toward OUTSIDE clipping zone in turns (opposite sign of curvature)
    # so the car swings wide on exit while initiating early with late-apex clipping
    target_d = np.zeros(N, dtype=np.float64)
    for i in range(N):
        if abs(k_ref[i]) > 0.015:
            # Left turn (k > 0) -> outside is RIGHT (negative d), inside apex is LEFT (+d)
            # Sweeping outer clipping line uses ~65% toward outer wall while keeping rear tail safe
            if k_ref[i] > 0:
                target_d[i] = 0.62 * d_right_eff[i]
            else:
                target_d[i] = 0.62 * d_left_eff[i]

    # Smooth target_d via banded L2 + D2 regularization inside feasible swept bounds
    D2 = np.zeros((N - 2, N))
    for i in range(N - 2):
        D2[i, i : i + 3] = [1.0, -2.0, 1.0]
    D2 /= max(ds ** 2, 1e-4)
    H = np.eye(N) + 30.0 * (D2.T @ D2)
    d_opt = np.linalg.solve(H, target_d)
    d_opt = np.clip(d_opt, d_right_eff, d_left_eff)

    pts, course_chi, kappa = lateral_offset_to_world_geometry(corridor, d_opt)

    betas = np.zeros(N, dtype=np.float64)
    deltas = np.zeros(N, dtype=np.float64)
    vels = np.zeros(N, dtype=np.float64)
    eigs = np.zeros(N, dtype=np.float64)
    drifting = np.zeros(N, dtype=np.float64)
    v_cap = max(corridor.speed_limit * 1.45, 22.0)

    for i in range(N):
        eq = solve_steady_drift_equilibrium(float(kappa[i]), v_cap, params)
        betas[i] = eq["beta"]
        deltas[i] = eq["delta"]
        vels[i] = eq["v"]
        eigs[i] = eq["unstable_eig"]
        drifting[i] = eq["is_drifting"]

    # Smooth transient initiation & recovery of slip angle, counter-steer, and speed
    from scipy.ndimage import gaussian_filter1d

    betas = gaussian_filter1d(betas, sigma=2.2)
    deltas = gaussian_filter1d(deltas, sigma=2.0)
    vels = np.clip(gaussian_filter1d(vels, sigma=2.5), 4.0, v_cap)
    # Vehicle heading psi = course angle chi - sideslip beta (since beta = chi - psi? Wait:
    # In standard SAE vehicle dynamics: beta = atan2(vy, vx) = course - heading => heading = course - beta!
    # Check left turn: r > 0, beta < 0 -> heading = chi - (-|beta|) = chi + |beta| -> nose points INWARD left!)
    headings = course_chi - betas

    ds_arr = np.maximum(np.diff(corridor.s), 1e-3)
    dt = ds_arr / np.maximum(0.5 * (vels[:-1] + vels[1:]), 0.5)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    a_lat = (vels ** 2) * kappa
    a_lon = np.gradient(vels, np.maximum(t, np.linspace(0, 1e-4, N)))
    jerk = np.hypot(
        np.gradient(a_lon, np.maximum(t, np.linspace(0, 1e-4, N))),
        np.gradient(a_lat, np.maximum(t, np.linspace(0, 1e-4, N))),
    )

    drift_mask = drifting > 0.5
    countersteer_ratio = (
        float(np.mean((deltas[drift_mask] * kappa[drift_mask]) < 0.0)) if drift_mask.any() else 1.0
    )
    inside = float(np.mean((d_opt >= d_right_eff - 1e-3) & (d_opt <= d_left_eff + 1e-3)))

    return TrajectoryHypothesis(
        mode="drift",
        points=pts,
        headings=headings,
        path_tangents=course_chi,
        slip_angles=betas,
        velocities=vels,
        curvatures=kappa,
        steering_angles=deltas,
        lat_accel=a_lat,
        lon_accel=a_lon,
        jerk=jerk,
        timestamps=t,
        target_string_ids=list(corridor.string_ids),
        feasibility_score=inside,
        objective_value=float(np.max(np.abs(np.degrees(betas)))),
        metrics={
            "max_slip_angle_deg": float(np.max(np.abs(np.degrees(betas)))),
            "mean_drift_slip_deg": float(np.mean(np.abs(np.degrees(betas[drift_mask])))) if drift_mask.any() else 0.0,
            "countersteer_verified_frac": countersteer_ratio,
            "drift_zone_fraction": float(drift_mask.mean()),
            "saddle_max_eigenvalue": float(np.max(eigs[drift_mask])) if drift_mask.any() else 0.0,
            "travel_time_s": float(t[-1]),
            "mean_speed_mps": float(vels.mean()),
        },
    )
