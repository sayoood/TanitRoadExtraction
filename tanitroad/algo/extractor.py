"""System A: TanitAlgo-STRF — Pure Mathematical / Algorithmic String-Theoretic Road Extractor.

Zero learned weights at runtime. Operates strictly on TanitMapping `blend_v2` BEV probability maps
and ego-motion data (`TanitMapFrame`), implementing the four STRF mathematical pillars:
  1. Riemannian Map Metric lifting & Generalized Polyakov-Willmore B-spline variational relaxation
  2. Topological Hole / Cycle detection for Closed S^1 Roundabout Rings & Medial Skeleton Graphs
  3. Chan-Paton D-Brane lane quantization (hypothesizing unmarked lanes from carriageway width)
  4. U(1)/Z2 Ego-Motion Gauge Field orientation, Cobordism Vertex decomposition, Gibbs Path-Integral
     multi-hypothesis ranking, and 5-Mode Trajectory Planning.
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, binary_opening, gaussian_filter, label
from skimage.morphology import skeletonize

from ..math_strf.cobordism import build_navigation_links, decompose_cobordism_vertices
from ..math_strf.gauge_field import (
    build_ego_gauge_field,
    chan_paton_lane_quantization,
    orient_string_with_gauge,
)
from ..math_strf.polyakov_action import (
    PolyakovConfig,
    RoadMetricField,
    build_road_metric_field,
    compute_polyakov_action,
    gibbs_hypothesis_weights,
    relax_string_polyakov,
    sample_field,
)
from ..math_strf.splines import evaluate_bspline, fit_polyakov_bspline
from ..schema import (
    ArrowKind,
    NavLink,
    NavLinkKind,
    RoadArrow,
    RoadExtractionOutput,
    RoadString,
    StringKind,
    WorldsheetHypothesis,
)
from ..tanit_bridge.blend_v2_adapter import TanitMapFrame
from ..tanit_bridge.grid import RoadGrid
from ..trajectories.planner import plan_trajectory_suite


def _detect_roundabout_rings(
    metric: RoadMetricField,
    cfg: PolyakovConfig,
    start_id: int,
    right_hand_traffic: bool = True,
) -> tuple[list[RoadString], np.ndarray]:
    """Detect closed S^1 roundabout circulatory rings via topological hole analysis in drivable mask."""
    grid = metric.grid
    drv_bin = binary_closing(metric.drivable_prob > 0.36, iterations=2)
    filled = binary_fill_holes(drv_bin)
    holes = filled & (~drv_bin)

    labeled, n_holes = label(holes)
    rings: list[RoadString] = []
    ring_exclusion_mask = np.zeros_like(drv_bin)
    sid = start_id

    for hid in range(1, n_holes + 1):
        comp = labeled == hid
        area_m2 = float(comp.sum()) * (grid.res ** 2)
        # Physical roundabout central island area: radius ~ 2.5 m to 22 m -> area ~ 20 to 1500 m^2
        if not (16.0 <= area_m2 <= 1800.0):
            continue
        ys_idx, xs_idx = np.nonzero(comp)  # note: axis 0 = row (x), axis 1 = col (y)
        rc = np.stack([ys_idx, xs_idx], axis=-1)
        xy = grid.rc_to_xy(rc)
        center = xy.mean(axis=0)
        radii = np.linalg.norm(xy - center[None, :], axis=-1)
        r_inner = float(np.percentile(radii, 92))
        # Circularity check: area / (pi * r^2)
        circ = area_m2 / max(math.pi * (r_inner ** 2), 1.0)
        if circ < 0.42 or r_inner < 2.2 or r_inner > 24.0:
            continue

        # Probe circulatory drivable annulus around the island
        r_ring = r_inner + 3.2
        thetas = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        # CCW (+1) for right-hand traffic, CW (-1) for left-hand traffic
        winding = 1 if right_hand_traffic else -1
        if winding < 0:
            thetas = thetas[::-1]
        ring_xy = center[None, :] + r_ring * np.stack([np.cos(thetas), np.sin(thetas)], axis=-1)
        drv_on_ring = sample_field(metric.drivable_prob, ring_xy, grid, cval=0.0)
        if float((drv_on_ring > 0.32).mean()) < 0.62:
            continue

        # Estimate outer circulatory width
        r_probe = np.linspace(r_inner + 0.5, r_inner + 12.0, 24)
        ann_xy = center[None, None, :] + r_probe[None, :, None] * np.stack([np.cos(thetas), np.sin(thetas)], axis=-1)[:, None, :]
        ann_drv = sample_field(metric.drivable_prob, ann_xy, grid, cval=0.0).mean(axis=0)
        valid_r = r_probe[ann_drv > 0.34]
        if len(valid_r) < 2:
            continue
        r_outer = float(valid_r.max())
        ring_w = float(np.clip(r_outer - r_inner, 3.2, 9.5))
        r_mid = 0.5 * (r_inner + r_outer)

        # Build & relax periodic closed S^1 cubic B-spline
        init_pts = center[None, :] + r_mid * np.stack([np.cos(thetas), np.sin(thetas)], axis=-1)
        ctrl = fit_polyakov_bspline(init_pts, n_ctrl=10, lam_willmore=0.12, lam_clothoid=0.03, closed=True)
        ctrl = relax_string_polyakov(ctrl, metric, cfg=cfg, closed=True, n_iters=6, step_size=0.14)
        ev = evaluate_bspline(ctrl, n_samples=64, closed=True)
        act = compute_polyakov_action(ctrl, metric, cfg=cfg, closed=True)

        conf = float(np.clip(0.55 * float(drv_on_ring.mean()) + 0.45 * circ, 0.35, 0.98))
        rings.append(
            RoadString(
                string_id=sid,
                kind=StringKind.ROUNDABOUT_RING,
                control_points=ctrl,
                samples=ev["samples"],
                tangents=ev["tangents"],
                curvature=ev["curvature"],
                arc_length=float(ev["arc_length"]),
                width=ring_w,
                is_closed=True,
                winding_number=winding,
                confidence=conf,
                obs_confidence=act["obs_confidence"],
                imagination_score=float(np.clip(1.0 - act["obs_confidence"], 0.0, 1.0)),
                polyakov_action=act["total_action"],
                chan_paton_index=0,
                chan_paton_multiplicity=max(1, int(round(ring_w / 3.8))),
                speed_limit_mps=9.5,
                meta={"center": center.tolist(), "r_inner": r_inner, "r_outer": r_outer},
            )
        )
        sid += 1

        # Mask out the roundabout circulatory zone from skeleton tracing so arm segments terminate cleanly at the ring
        X, Y = grid.centers_xy()
        ring_exclusion_mask |= np.hypot(X - center[0], Y - center[1]) < (r_outer - 0.6)

    return rings, ring_exclusion_mask


def _trace_skeleton_branches(mask: np.ndarray, grid: RoadGrid, min_len_m: float = 5.5) -> list[np.ndarray]:
    """Extract clean metric polylines from the medial skeleton of a binary drivable mask."""
    skel = skeletonize(mask)
    ys, xs = np.nonzero(skel)
    if len(ys) < 6:
        return []

    H, W = skel.shape
    pts_set = set(zip(ys.tolist(), xs.tolist()))
    # Build 8-connected pixel neighbor adjacency
    nbrs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in pts_set:
        ns = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                q = (r + dr, c + dc)
                if q in pts_set:
                    ns.append(q)
        nbrs[(r, c)] = ns

    # Nodes with deg != 2 are endpoints or branch junctions
    key_nodes = {p for p, ns in nbrs.items() if len(ns) != 2}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[np.ndarray] = []

    def trace_path(start: tuple[int, int], nxt: tuple[int, int]) -> list[tuple[int, int]]:
        path = [start, nxt]
        visited_edges.add((start, nxt))
        visited_edges.add((nxt, start))
        prev, cur = start, nxt
        while cur not in key_nodes:
            cands = [q for q in nbrs[cur] if q != prev]
            if not cands:
                break
            q = cands[0]
            if (cur, q) in visited_edges:
                break
            visited_edges.add((cur, q))
            visited_edges.add((q, cur))
            path.append(q)
            prev, cur = cur, q
        return path

    for p in key_nodes:
        for q in nbrs[p]:
            if (p, q) not in visited_edges:
                path = trace_path(p, q)
                rc = np.array(path, dtype=np.float64)
                xy = grid.rc_to_xy(rc)
                length = float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum())
                if length >= min_len_m:
                    polylines.append(xy)

    # Also capture pure closed/isolated loops with no degree != 2 node
    for p in pts_set:
        for q in nbrs[p]:
            if (p, q) not in visited_edges:
                path = trace_path(p, q)
                rc = np.array(path, dtype=np.float64)
                xy = grid.rc_to_xy(rc)
                length = float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum())
                if length >= min_len_m:
                    polylines.append(xy)

    # Split overly long multi-turn polylines at sharp bends (> 50 deg) so intersections decompose cleanly
    out: list[np.ndarray] = []
    for xy in polylines:
        if len(xy) < 12:
            out.append(xy)
            continue
        # Subsample every ~1.6 m for stable tangent bend detection
        step = max(1, int(round(1.6 / grid.res)))
        sub = xy[::step]
        if len(sub) < 4:
            out.append(xy)
            continue
        d = np.diff(sub, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
        cos_a = (d[:-1] * d[1:]).sum(axis=-1)
        sharp = np.where(cos_a < math.cos(math.radians(52.0)))[0] + 1
        if len(sharp) == 0:
            out.append(xy)
        else:
            cuts = [0] + (sharp * step).tolist() + [len(xy)]
            for a, b in zip(cuts[:-1], cuts[1:]):
                seg = xy[a:b]
                if len(seg) >= 5:
                    L = float(np.linalg.norm(np.diff(seg, axis=0), axis=-1).sum())
                    if L >= min_len_m:
                        out.append(seg)
    return out


def _extract_crosswalks(metric: RoadMetricField, start_id: int) -> list[RoadString]:
    """Extract crosswalk geometric bars from crosswalk probability connected components."""
    grid = metric.grid
    cw_bin = binary_closing(metric.crosswalk_prob > 0.25, iterations=1)
    labeled, n_cw = label(cw_bin)
    out: list[RoadString] = []
    sid = start_id
    for cid in range(1, n_cw + 1):
        comp = labeled == cid
        area = float(comp.sum()) * (grid.res ** 2)
        if area < 3.5:
            continue
        rs, cs = np.nonzero(comp)
        xy = grid.rc_to_xy(np.stack([rs, cs], axis=-1))
        center = xy.mean(axis=0)
        # Principal axis via SVD
        centered = xy - center[None, :]
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        proj = centered @ axis
        p0 = center + float(proj.min()) * axis
        p1 = center + float(proj.max()) * axis
        length = float(np.linalg.norm(p1 - p0))
        if length < 2.2:
            continue
        line = np.linspace(p0, p1, 8)
        ctrl = fit_polyakov_bspline(line, n_ctrl=4, lam_willmore=0.05, lam_clothoid=0.01)
        ev = evaluate_bspline(ctrl, n_samples=16)
        conf = float(np.clip(metric.crosswalk_prob[comp].mean() * 1.4, 0.25, 0.98))
        width = float(np.clip(area / max(length, 1.0), 1.8, 5.5))
        out.append(
            RoadString(
                string_id=sid,
                kind=StringKind.CROSSWALK,
                control_points=ctrl,
                samples=ev["samples"],
                tangents=ev["tangents"],
                curvature=ev["curvature"],
                arc_length=float(ev["arc_length"]),
                width=width,
                confidence=conf,
                obs_confidence=float(metric.coverage[comp].mean()),
                imagination_score=0.0,
                polyakov_action=0.2,
            )
        )
        sid += 1
    return out


def _extract_arrows(
    metric: RoadMetricField,
    lanes: list[RoadString],
    nav_links: list[NavLink],
    gauge_field: np.ndarray,
) -> list[RoadArrow]:
    """Extract observed paint arrows + augmented topological turning arrows linked to lanes."""
    grid = metric.grid
    arrows: list[RoadArrow] = []
    aid = 0

    # Pre-compute outgoing turn capabilities per lane from topology
    out_turns: dict[int, set[str]] = {}
    for lk in nav_links:
        if lk.kind in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE):
            continue
        deg = math.degrees(lk.turning_angle_rad)
        s = out_turns.setdefault(lk.src_id, set())
        if lk.kind == NavLinkKind.MERGE:
            s.add("merge_left" if deg > 0 else "merge_right")
        elif deg > 28.0:
            s.add("left")
        elif deg < -28.0:
            s.add("right")
        else:
            s.add("straight")

    def turns_to_arrow_kind(tset: set[str]) -> ArrowKind:
        if "left" in tset and "straight" in tset:
            return ArrowKind.STRAIGHT_LEFT
        if "right" in tset and "straight" in tset:
            return ArrowKind.STRAIGHT_RIGHT
        if "left" in tset and "right" in tset:
            return ArrowKind.LEFT_RIGHT
        if "left" in tset:
            return ArrowKind.LEFT
        if "right" in tset:
            return ArrowKind.RIGHT
        if "merge_left" in tset:
            return ArrowKind.MERGE_LEFT
        if "merge_right" in tset:
            return ArrowKind.MERGE_RIGHT
        return ArrowKind.STRAIGHT

    # 1. Directly observed arrows from `arrow-text` BEV channel
    arr_bin = binary_dilation(metric.arrow_prob > 0.20, iterations=1)
    labeled, n_arr = label(arr_bin)
    covered_lanes: set[int] = set()
    for cid in range(1, n_arr + 1):
        comp = labeled == cid
        area = float(comp.sum()) * (grid.res ** 2)
        if area < 0.65:
            continue
        rs, cs = np.nonzero(comp)
        xy = grid.rc_to_xy(np.stack([rs, cs], axis=-1))
        pos = xy.mean(axis=0)
        # Link to nearest lane centerline
        best_lane, best_d, best_t = None, 99.0, np.array([1.0, 0.0])
        for st in lanes:
            dists = np.linalg.norm(st.samples - pos[None, :], axis=-1)
            k = int(np.argmin(dists))
            if float(dists[k]) < best_d:
                best_d = float(dists[k])
                best_lane = st
                best_t = st.tangents[k]
        if best_lane is not None and best_d < 3.5:
            kind = turns_to_arrow_kind(out_turns.get(best_lane.string_id, {"straight"}))
            covered_lanes.add(best_lane.string_id)
            direction = best_t
            linked_id = best_lane.string_id
        else:
            gx = float(sample_field(gauge_field[0], pos[None, :], grid, cval=1.0)[0])
            gy = float(sample_field(gauge_field[1], pos[None, :], grid, cval=0.0)[0])
            nrm = math.hypot(gx, gy) + 1e-6
            direction = np.array([gx / nrm, gy / nrm])
            kind = ArrowKind.STRAIGHT
            linked_id = None
        conf = float(np.clip(metric.arrow_prob[comp].mean() * 1.8, 0.30, 0.98))
        arrows.append(
            RoadArrow(
                arrow_id=aid,
                kind=kind,
                position=pos,
                direction=direction,
                confidence=conf,
                linked_string_id=linked_id,
                is_augmented=False,
            )
        )
        aid += 1

    # 2. Augmented / inferred directional arrows for turning / merging / splitting lanes without visible paint
    for st in lanes:
        if st.string_id in covered_lanes or st.is_closed or st.arc_length < 8.0:
            continue
        tset = out_turns.get(st.string_id)
        if tset and (tset != {"straight"} or st.obs_confidence > 0.5):
            idx = int(len(st.samples) * 0.78)
            kind = turns_to_arrow_kind(tset)
            arrows.append(
                RoadArrow(
                    arrow_id=aid,
                    kind=kind,
                    position=st.samples[idx].copy(),
                    direction=st.tangents[idx].copy(),
                    confidence=float(np.clip(0.68 * st.confidence, 0.25, 0.90)),
                    linked_string_id=st.string_id,
                    is_augmented=True,
                )
            )
            aid += 1

    return arrows


class TanitAlgoExtractor:
    """System A: Pure Algorithmic String-Theoretic Road Extractor (TanitAlgo-STRF)."""

    def __init__(
        self,
        polyakov_cfg: PolyakovConfig = PolyakovConfig(),
        n_hypotheses: int = 3,
        right_hand_traffic: bool = True,
        plan_trajectories: bool = True,
    ):
        self.cfg = polyakov_cfg
        self.n_hypotheses = n_hypotheses
        self.right_hand_traffic = right_hand_traffic
        self.plan_trajectories = plan_trajectories

    def _build_single_hypothesis(
        self,
        metric: RoadMetricField,
        gauge: np.ndarray,
        nominal_lane_width: float,
        cfg: PolyakovConfig,
        max_connect_dist: float,
        ego_v: float,
        desc: str,
        hyp_id: int,
    ) -> WorldsheetHypothesis:
        strings: list[RoadString] = []
        sid = 0

        # 1. Detect closed S^1 roundabout rings first
        rings, ring_mask = _detect_roundabout_rings(
            metric, cfg=cfg, start_id=sid, right_hand_traffic=self.right_hand_traffic
        )
        strings.extend(rings)
        sid += len(rings)

        # 2. Skeletonize remaining drivable corridors
        drv_clean = binary_closing(metric.drivable_prob > 0.36, iterations=2)
        drv_clean = binary_opening(drv_clean, iterations=1)
        drv_corridors = drv_clean & (~ring_mask)
        branches = _trace_skeleton_branches(drv_corridors, metric.grid, min_len_m=5.5)

        # 3. For each branch, quantize into Chan-Paton lanes & D-brane boundaries
        for branch_xy in branches:
            spine_ctrl = fit_polyakov_bspline(branch_xy, n_ctrl=8, lam_willmore=0.10, lam_clothoid=0.03)
            lane_dicts = chan_paton_lane_quantization(
                spine_ctrl,
                metric,
                nominal_lane_width=nominal_lane_width,
                max_lanes=5,
                allow_unmarked_hypotheses=True,
            )
            left_bid: int | None = None
            right_bid: int | None = None

            # Emit D-brane road boundaries
            for ld in lane_dicts:
                if ld["left_boundary_ctrl"] is not None:
                    b_ctrl = relax_string_polyakov(
                        ld["left_boundary_ctrl"], metric, cfg=cfg, is_boundary=True, n_iters=4, step_size=0.12
                    )
                    b_ev = evaluate_bspline(b_ctrl, n_samples=48)
                    b_act = compute_polyakov_action(b_ctrl, metric, cfg=cfg, is_boundary=True)
                    left_bid = sid
                    strings.append(
                        RoadString(
                            string_id=sid,
                            kind=StringKind.BOUNDARY_LEFT,
                            control_points=b_ctrl,
                            samples=b_ev["samples"],
                            tangents=b_ev["tangents"],
                            curvature=b_ev["curvature"],
                            arc_length=float(b_ev["arc_length"]),
                            width=0.3,
                            confidence=float(np.clip(math.exp(-0.22 * b_act["total_action"]), 0.25, 0.98)),
                            obs_confidence=b_act["obs_confidence"],
                            imagination_score=float(np.clip(1.0 - b_act["obs_confidence"], 0.0, 1.0)),
                            polyakov_action=b_act["total_action"],
                        )
                    )
                    sid += 1
                if ld["right_boundary_ctrl"] is not None:
                    b_ctrl = relax_string_polyakov(
                        ld["right_boundary_ctrl"], metric, cfg=cfg, is_boundary=True, n_iters=4, step_size=0.12
                    )
                    b_ev = evaluate_bspline(b_ctrl, n_samples=48)
                    b_act = compute_polyakov_action(b_ctrl, metric, cfg=cfg, is_boundary=True)
                    right_bid = sid
                    strings.append(
                        RoadString(
                            string_id=sid,
                            kind=StringKind.BOUNDARY_RIGHT,
                            control_points=b_ctrl,
                            samples=b_ev["samples"],
                            tangents=b_ev["tangents"],
                            curvature=b_ev["curvature"],
                            arc_length=float(b_ev["arc_length"]),
                            width=0.3,
                            confidence=float(np.clip(math.exp(-0.22 * b_act["total_action"]), 0.25, 0.98)),
                            obs_confidence=b_act["obs_confidence"],
                            imagination_score=float(np.clip(1.0 - b_act["obs_confidence"], 0.0, 1.0)),
                            polyakov_action=b_act["total_action"],
                        )
                    )
                    sid += 1

            # Emit Polyakov-relaxed lane centerlines
            n_cp = len(lane_dicts)
            for ld in lane_dicts:
                l_ctrl = relax_string_polyakov(
                    ld["control_points"], metric, cfg=cfg, is_boundary=False, n_iters=6, step_size=0.14
                )
                lat_rank = ld["chan_paton_index"] - 0.5 * (n_cp - 1)
                l_ctrl, dir_conf = orient_string_with_gauge(
                    l_ctrl, gauge, metric.grid, right_hand_traffic=self.right_hand_traffic, lateral_rank_offset=lat_rank
                )
                ev = evaluate_bspline(l_ctrl, n_samples=48)
                if float(ev["arc_length"]) < 4.5:
                    continue
                act = compute_polyakov_action(l_ctrl, metric, cfg=cfg, is_boundary=False)
                conf = float(
                    np.clip(
                        0.55 * math.exp(-0.30 * act["total_action"]) + 0.45 * ld["obs_confidence"],
                        0.15,
                        0.98,
                    )
                )
                skind = StringKind.CENTERLINE_IMAGINED if ld["is_imagined"] else StringKind.CENTERLINE_OBSERVED
                strings.append(
                    RoadString(
                        string_id=sid,
                        kind=skind,
                        control_points=l_ctrl,
                        samples=ev["samples"],
                        tangents=ev["tangents"],
                        curvature=ev["curvature"],
                        arc_length=float(ev["arc_length"]),
                        width=ld["width"],
                        is_closed=False,
                        confidence=conf,
                        obs_confidence=ld["obs_confidence"],
                        imagination_score=ld["imagination_score"],
                        polyakov_action=act["total_action"],
                        chan_paton_index=ld["chan_paton_index"],
                        chan_paton_multiplicity=ld["chan_paton_multiplicity"],
                        left_boundary_id=left_bid,
                        right_boundary_id=right_bid,
                        direction_confidence=dir_conf,
                        speed_limit_mps=19.4 if n_cp >= 3 else 13.9,
                    )
                )
                sid += 1

        # 4. Crosswalks
        cws = _extract_crosswalks(metric, start_id=sid)
        strings.extend(cws)
        sid += len(cws)

        # 5. Topological navigation links, cobordism decomposition, Betti/Euler invariants
        nav_links = build_navigation_links(strings, max_connect_dist=max_connect_dist)
        vertices, summary, envs = decompose_cobordism_vertices(strings, nav_links)
        lanes = [
            s
            for s in strings
            if s.kind in (StringKind.CENTERLINE_OBSERVED, StringKind.CENTERLINE_IMAGINED, StringKind.ROUNDABOUT_RING)
        ]
        arrows = _extract_arrows(metric, lanes, nav_links, gauge)

        # Total worldsheet action combines mean string action + lane-width prior penalty
        mean_act = summary.total_polyakov_action / max(len(lanes), 1)
        width_prior_pen = 0.25 * ((nominal_lane_width - 3.5) ** 2)
        worldsheet_action = float(mean_act + width_prior_pen + (0.6 if len(lanes) == 0 else 0.0))

        return WorldsheetHypothesis(
            hypothesis_id=hyp_id,
            posterior_weight=1.0,
            worldsheet_action=worldsheet_action,
            strings=strings,
            nav_links=nav_links,
            vertices=vertices,
            arrows=arrows,
            environments=envs,
            strf_summary=summary,
            trajectories={},
            description=desc,
        )

    def extract(
        self,
        frame: TanitMapFrame,
        ai_drivable_boost: np.ndarray | None = None,
        ai_centerline_boost: np.ndarray | None = None,
        ai_gauge_field: np.ndarray | None = None,
    ) -> RoadExtractionOutput:
        """Run full multi-hypothesis algorithmic extraction on one TanitMapFrame."""
        t0 = time.perf_counter()
        metric = build_road_metric_field(
            frame.probs,
            frame.coverage,
            frame.grid,
            ai_drivable_boost=ai_drivable_boost,
            ai_centerline_boost=ai_centerline_boost,
        )
        gauge = build_ego_gauge_field(
            metric,
            frame.ego_history_xy,
            ego_velocity_mps=frame.velocity_mps,
            ai_gauge_field=ai_gauge_field,
        )

        # Construct K = 3 physically distinct String Path-Integral hypotheses
        hyp_specs = [
            (3.5, self.cfg, 18.0, "MAP Nominal Chan-Paton (3.5m) Polyakov-Willmore Manifold"),
            (
                3.0,
                PolyakovConfig(
                    tension=self.cfg.tension,
                    alpha_willmore=self.cfg.alpha_willmore * 0.9,
                    beta_clothoid=self.cfg.beta_clothoid * 0.9,
                ),
                16.0,
                "High-Multiplicity Urban Hypothesis (3.0m Chan-Paton Quantization)",
            ),
            (
                4.1,
                PolyakovConfig(
                    tension=self.cfg.tension * 0.75,
                    alpha_willmore=self.cfg.alpha_willmore * 1.9,
                    beta_clothoid=self.cfg.beta_clothoid * 1.9,
                ),
                24.0,
                "High-Rigidity Occlusion-Bridging Geodesic Hypothesis (4.1m)",
            ),
        ][: max(1, self.n_hypotheses)]

        hyps = [
            self._build_single_hypothesis(
                metric, gauge, lw, pcfg, mcd, frame.velocity_mps, desc, idx
            )
            for idx, (lw, pcfg, mcd, desc) in enumerate(hyp_specs)
        ]

        # Rank via String Path Integral Gibbs weights w_k = exp(-S_k / T) / Z
        weights = gibbs_hypothesis_weights([h.worldsheet_action for h in hyps], temperature=self.cfg.gibbs_temp)
        for h, w in zip(hyps, weights):
            h.posterior_weight = float(w)
        hyps.sort(key=lambda h: h.posterior_weight, reverse=True)
        for idx, h in enumerate(hyps):
            h.hypothesis_id = idx

        # Solve 5-mode optimal trajectory suite on the MAP hypothesis
        if self.plan_trajectories and hyps:
            hyps[0].trajectories = plan_trajectory_suite(
                hyps[0].strings,
                hyps[0].nav_links,
                metric,
                ego_v=max(frame.velocity_mps, 8.0),
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Compute dense imagination & epistemic uncertainty maps for visualization & fusion
        imag_mask = np.clip((1.0 - metric.coverage) * metric.drivable_prob + 0.5 * (metric.marking_prob < 0.03) * metric.drivable_prob, 0.0, 1.0)
        epistemic = np.clip(0.6 * metric.entropy + 0.4 * (1.0 - metric.coverage), 0.0, 1.0)

        return RoadExtractionOutput(
            method="algo_strf",
            timestamp_s=frame.timestamp_s,
            ego_pose_se2=frame.T_world_ego.copy(),
            ego_velocity_mps=frame.velocity_mps,
            ego_yaw_rate_rps=frame.yaw_rate_rps,
            hypotheses=hyps,
            dense_gauge_field=gauge,
            dense_imagination_mask=imag_mask.astype(np.float32),
            dense_epistemic_unc=epistemic.astype(np.float32),
            dense_drivable_completed=metric.drivable_prob.astype(np.float32),
            dense_centerline_field=np.clip(1.0 - 0.35 * metric.centerline_potential, 0.0, 1.0).astype(np.float32),
            latency_ms=dt_ms,
        )
