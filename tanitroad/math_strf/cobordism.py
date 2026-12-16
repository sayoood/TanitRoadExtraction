"""String-Theoretic Topological Cobordism, Homotopy & Artin Braid Analyzer.

Decomposes an extracted road graph into elementary 2D TQFT / string interaction vertices:
  - Cylinder (1 -> 1)
  - Splitting Pair-of-Pants Y_{1->2} (divergence / ramp exit / turning pocket)
  - Merging Pair-of-Pants Y_{2->1} (zipper merge / on-ramp)
  - 3-way / 4-way / Y / multi-way scattering vertices (intersections)
  - Closed-String S^1 Hub + Open-Closed Couplings (roundabouts)

Computes exact algebraic-topological invariants:
  - Betti numbers (beta_0 = connected components, beta_1 = independent homology cycles)
  - Euler characteristic chi = V - E
  - Artin braid crossing complexity between lane strands
  - String-interaction spectrum & global environment classification
"""
from __future__ import annotations

import math
from typing import Sequence

import networkx as nx
import numpy as np

from ..schema import (
    EnvironmentKind,
    InteractionVertex,
    InteractionVertexKind,
    NavLink,
    NavLinkKind,
    RoadString,
    StringKind,
    StringTheoreticSummary,
)
from .splines import evaluate_bspline, hermite_willmore_connector


def _segments_intersect(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> int:
    """Return signed crossing orientation (+1 / -1) if open segments (a0,a1) & (b0,b1) cross, else 0."""
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = ccw(a0, a1, b0)
    d2 = ccw(a0, a1, b1)
    d3 = ccw(b0, b1, a0)
    d4 = ccw(b0, b1, a1)
    if (d1 * d2 < -1e-6) and (d3 * d4 < -1e-6):
        return 1 if d1 > 0 else -1
    return 0


def compute_braid_complexity(centerlines: Sequence[RoadString]) -> tuple[int, dict[tuple[int, int], int]]:
    """Fast vectorized Artin braid crossing count & signs between lane strings."""
    total = 0
    crossings: dict[tuple[int, int], int] = {}
    n = len(centerlines)
    if n < 2:
        return 0, crossings
    # Subsample each centerline to 8 points (7 segments) for O(1) vectorized intersection test
    subs = [s.samples[np.linspace(0, len(s.samples) - 1, min(8, len(s.samples))).astype(int)] for s in centerlines]
    bboxes = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in subs])

    for i in range(n):
        pi = subs[i]
        if len(pi) < 2:
            continue
        a0, a1 = pi[:-1], pi[1:]  # (A, 2)
        bi = bboxes[i]
        for j in range(i + 1, n):
            bj = bboxes[j]
            if bi[2] < bj[0] or bj[2] < bi[0] or bi[3] < bj[1] or bj[3] < bi[1]:
                continue
            pj = subs[j]
            if len(pj) < 2:
                continue
            b0, b1 = pj[:-1], pj[1:]  # (B, 2)
            # Vectorized CCW tests across (A, B)
            ax, ay = a1[:, 0:1] - a0[:, 0:1], a1[:, 1:2] - a0[:, 1:2]  # (A, 1)
            d1 = (b0[None, :, 1] - a0[:, None, 1]) * ax - ay * (b0[None, :, 0] - a0[:, None, 0])
            d2 = (b1[None, :, 1] - a0[:, None, 1]) * ax - ay * (b1[None, :, 0] - a0[:, None, 0])
            m1 = (d1 * d2) < -1e-5
            if not m1.any():
                continue
            bx, by = b1[None, :, 0] - b0[None, :, 0], b1[None, :, 1] - b0[None, :, 1]  # (1, B)
            d3 = (a0[:, None, 1] - b0[None, :, 1]) * bx - by * (a0[:, None, 0] - b0[None, :, 0])
            d4 = (a1[:, None, 1] - b0[None, :, 1]) * bx - by * (a1[:, None, 0] - b0[None, :, 0])
            hit = m1 & ((d3 * d4) < -1e-5)
            if hit.any():
                idx = np.argwhere(hit)[0]
                sign = 1 if d1[idx[0], idx[1]] > 0 else -1
                total += 1
                crossings[(centerlines[i].string_id, centerlines[j].string_id)] = sign
    return total, crossings


def build_navigation_links(
    strings: Sequence[RoadString],
    max_connect_dist: float = 18.0,
    max_turn_deg: float = 115.0,
    lateral_dist_range: tuple[float, float] = (2.3, 4.9),
) -> list[NavLink]:
    """Infer directed lane-to-lane navigation links and lateral lane-change links from geometry + topology.

    Combines TopoLogic-style endpoint-distance compatibility with G1 tangent alignment and
    minimal-Willmore virtual connectors across intersections and roundabouts.
    """
    lanes = [
        s
        for s in strings
        if s.kind
        in (
            StringKind.CENTERLINE_OBSERVED,
            StringKind.CENTERLINE_IMAGINED,
            StringKind.ROUNDABOUT_RING,
            StringKind.CONNECTOR_VIRTUAL,
        )
    ]
    _, crossings = compute_braid_complexity(lanes)
    links: list[NavLink] = []
    seen_pairs: set[tuple[int, int, str]] = set()

    for s_i in lanes:
        p_end = s_i.samples[-1]
        t_end = s_i.tangents[-1]
        for s_j in lanes:
            if s_i.string_id == s_j.string_id:
                continue

            # 1. Open -> Closed Roundabout S^1 coupling
            if (not s_i.is_closed) and s_j.is_closed:
                dists = np.linalg.norm(s_j.samples - p_end[None, :], axis=-1)
                idx = int(np.argmin(dists))
                d_min = float(dists[idx])
                if d_min < 9.0:
                    t_ring = s_j.tangents[idx]
                    align = float(np.dot(t_end, t_ring))
                    if align > -0.25:
                        g_score = float(np.exp(-d_min / 5.0) * np.clip(0.5 + 0.5 * align, 0.2, 1.0))
                        key = (s_i.string_id, s_j.string_id, NavLinkKind.ROUNDABOUT_ENTER.value)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            conn = hermite_willmore_connector(p_end, t_end, s_j.samples[idx], t_ring, n_ctrl=6)
                            links.append(
                                NavLink(
                                    src_id=s_i.string_id,
                                    dst_id=s_j.string_id,
                                    kind=NavLinkKind.ROUNDABOUT_ENTER,
                                    confidence=float(np.clip(g_score * min(s_i.confidence, s_j.confidence), 0.1, 0.99)),
                                    geom_compatibility=g_score,
                                    semantic_compatibility=0.9,
                                    turning_angle_rad=float(math.atan2(
                                        t_end[0] * t_ring[1] - t_end[1] * t_ring[0],
                                        float(np.clip(align, -1.0, 1.0)),
                                    )),
                                    connector_points=evaluate_bspline(conn, n_samples=16)["samples"],
                                )
                            )
                continue

            # 2. Closed Roundabout S^1 -> Open Exit coupling
            if s_i.is_closed and (not s_j.is_closed):
                p_start = s_j.samples[0]
                t_start = s_j.tangents[0]
                dists = np.linalg.norm(s_i.samples - p_start[None, :], axis=-1)
                idx = int(np.argmin(dists))
                d_min = float(dists[idx])
                if d_min < 9.0:
                    t_ring = s_i.tangents[idx]
                    align = float(np.dot(t_ring, t_start))
                    if align > -0.25:
                        g_score = float(np.exp(-d_min / 5.0) * np.clip(0.5 + 0.5 * align, 0.2, 1.0))
                        key = (s_i.string_id, s_j.string_id, NavLinkKind.ROUNDABOUT_EXIT.value)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            conn = hermite_willmore_connector(s_i.samples[idx], t_ring, p_start, t_start, n_ctrl=6)
                            links.append(
                                NavLink(
                                    src_id=s_i.string_id,
                                    dst_id=s_j.string_id,
                                    kind=NavLinkKind.ROUNDABOUT_EXIT,
                                    confidence=float(np.clip(g_score * min(s_i.confidence, s_j.confidence), 0.1, 0.99)),
                                    geom_compatibility=g_score,
                                    semantic_compatibility=0.9,
                                    turning_angle_rad=float(math.atan2(
                                        t_ring[0] * t_start[1] - t_ring[1] * t_start[0],
                                        float(np.clip(align, -1.0, 1.0)),
                                    )),
                                    connector_points=evaluate_bspline(conn, n_samples=16)["samples"],
                                )
                            )
                continue

            if s_i.is_closed or s_j.is_closed:
                continue

            # 3. Longitudinal successor / intersection / split / merge connection
            p_start = s_j.samples[0]
            t_start = s_j.tangents[0]
            delta = p_start - p_end
            dist = float(np.linalg.norm(delta))
            if dist <= max_connect_dist:
                if dist < 1.5:
                    dir_align = 1.0
                else:
                    u_dir = delta / dist
                    dir_align = float(np.dot(t_end, u_dir))
                tng_dot = float(np.clip(np.dot(t_end, t_start), -1.0, 1.0))
                turn_rad = float(math.atan2(t_end[0] * t_start[1] - t_end[1] * t_start[0], tng_dot))
                turn_deg = abs(math.degrees(turn_rad))

                # Must lie roughly forward of s_i's exit and within physical turning envelope
                if dir_align > 0.15 and turn_deg <= max_turn_deg:
                    # Also ensure destination doesn't point back toward origin
                    back_check = 1.0 if dist < 1.5 else float(np.dot(t_start, delta / dist))
                    if back_check > 0.05:
                        g_dist = math.exp(-dist / 10.5)
                        g_ang = max(0.0, math.cos(math.radians(turn_deg * 0.65)))
                        g_score = float(np.clip(0.55 * g_dist + 0.45 * g_ang, 0.0, 1.0))
                        if dist < 2.2:
                            g_score = max(g_score, 0.85 * g_ang)
                        if g_score > 0.38:
                            if turn_deg > 28.0:
                                lkind = (
                                    NavLinkKind.INTERSECTION_TURN_LEFT
                                    if turn_rad > 0
                                    else NavLinkKind.INTERSECTION_TURN_RIGHT
                                )
                            elif dist > 5.0:
                                lkind = NavLinkKind.INTERSECTION_STRAIGHT
                            else:
                                lkind = NavLinkKind.SUCCESSOR

                            key = (s_i.string_id, s_j.string_id, lkind.value)
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                conn_pts = None
                                if dist > 1.2:
                                    c_ctrl = hermite_willmore_connector(p_end, t_end, p_start, t_start, n_ctrl=6)
                                    conn_pts = evaluate_bspline(c_ctrl, n_samples=16)["samples"]
                                b_sign = crossings.get(
                                    (min(s_i.string_id, s_j.string_id), max(s_i.string_id, s_j.string_id)), 0
                                )
                                links.append(
                                    NavLink(
                                        src_id=s_i.string_id,
                                        dst_id=s_j.string_id,
                                        kind=lkind,
                                        confidence=float(np.clip(g_score * math.sqrt(s_i.confidence * s_j.confidence), 0.1, 0.99)),
                                        geom_compatibility=g_score,
                                        semantic_compatibility=0.82,
                                        braid_crossing=b_sign,
                                        turning_angle_rad=turn_rad,
                                        connector_points=conn_pts,
                                    )
                                )

            # 4. Lateral neighbor (left/right lane change) link for co-directional parallel lanes
            mid_i = s_i.samples[len(s_i.samples) // 2]
            t_mid_i = s_i.tangents[len(s_i.tangents) // 2]
            dists_j = np.linalg.norm(s_j.samples - mid_i[None, :], axis=-1)
            k_near = int(np.argmin(dists_j))
            lat_d = float(dists_j[k_near])
            if lateral_dist_range[0] <= lat_d <= lateral_dist_range[1]:
                t_near_j = s_j.tangents[k_near]
                if float(np.dot(t_mid_i, t_near_j)) > 0.85:
                    vec = s_j.samples[k_near] - mid_i
                    # Signed lateral projection (left = +1, right = -1)
                    lat_proj = float(-t_mid_i[1] * vec[0] + t_mid_i[0] * vec[1])
                    lon_proj = abs(float(t_mid_i[0] * vec[0] + t_mid_i[1] * vec[1]))
                    if lon_proj < 2.2 and abs(lat_proj) >= lateral_dist_range[0]:
                        lkind = NavLinkKind.LEFT_CHANGE if lat_proj > 0 else NavLinkKind.RIGHT_CHANGE
                        key = (s_i.string_id, s_j.string_id, lkind.value)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            g_lat = float(math.exp(-((abs(lat_proj) - 3.5) / 1.5) ** 2))
                            links.append(
                                NavLink(
                                    src_id=s_i.string_id,
                                    dst_id=s_j.string_id,
                                    kind=lkind,
                                    confidence=float(np.clip(g_lat * min(s_i.confidence, s_j.confidence), 0.15, 0.98)),
                                    geom_compatibility=g_lat,
                                    semantic_compatibility=0.88,
                                    turning_angle_rad=0.0,
                                )
                            )

    # Upgrade SUCCESSOR links to SPLIT / MERGE when out-degree > 1 or in-degree > 1 at same cluster
    out_cnt: dict[int, int] = {}
    in_cnt: dict[int, int] = {}
    long_links = [
        lk
        for lk in links
        if lk.kind not in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
    ]
    for lk in long_links:
        out_cnt[lk.src_id] = out_cnt.get(lk.src_id, 0) + 1
        in_cnt[lk.dst_id] = in_cnt.get(lk.dst_id, 0) + 1
    for lk in long_links:
        if lk.kind == NavLinkKind.SUCCESSOR:
            if out_cnt.get(lk.src_id, 0) >= 2:
                lk.kind = NavLinkKind.SPLIT
            elif in_cnt.get(lk.dst_id, 0) >= 2:
                lk.kind = NavLinkKind.MERGE

    return links


def decompose_cobordism_vertices(
    strings: Sequence[RoadString],
    nav_links: Sequence[NavLink],
    cluster_radius: float = 11.0,
) -> tuple[list[InteractionVertex], StringTheoreticSummary, dict[str, float]]:
    """Decompose the road graph into String Interaction Vertices, Betti/Euler invariants, and scene types."""
    lanes = [
        s
        for s in strings
        if s.kind
        in (
            StringKind.CENTERLINE_OBSERVED,
            StringKind.CENTERLINE_IMAGINED,
            StringKind.ROUNDABOUT_RING,
            StringKind.CONNECTOR_VIRTUAL,
        )
    ]
    by_id = {s.string_id: s for s in lanes}

    # Build undirected & directed topological graphs
    G_dir = nx.DiGraph()
    G_und = nx.Graph()
    for s in lanes:
        G_dir.add_node(s.string_id)
        G_und.add_node(s.string_id)

    long_links = [
        lk
        for lk in nav_links
        if lk.kind not in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
        and lk.src_id in by_id
        and lk.dst_id in by_id
    ]
    for lk in long_links:
        G_dir.add_edge(lk.src_id, lk.dst_id, kind=lk.kind.value, conf=lk.confidence)
        G_und.add_edge(lk.src_id, lk.dst_id)

    vertices: list[InteractionVertex] = []
    vid = 0

    # 1. Closed-String Roundabout Hubs (S^1)
    closed_rings = [s for s in lanes if s.is_closed or s.kind == StringKind.ROUNDABOUT_RING]
    for ring in closed_rings:
        center = ring.samples.mean(axis=0)
        radii = np.linalg.norm(ring.samples - center[None, :], axis=-1)
        r_mean = float(radii.mean())
        incident = [ring.string_id]
        in_d, out_d = 0, 0
        for lk in long_links:
            if lk.dst_id == ring.string_id:
                incident.append(lk.src_id)
                in_d += 1
            elif lk.src_id == ring.string_id:
                incident.append(lk.dst_id)
                out_d += 1
        vertices.append(
            InteractionVertex(
                vertex_id=vid,
                kind=InteractionVertexKind.ROUNDABOUT_RING,
                center=center,
                radius=r_mean + 0.5 * ring.width,
                incident_string_ids=sorted(set(incident)),
                in_degree=in_d,
                out_degree=out_d,
                confidence=ring.confidence,
                euler_contribution=-max(1, in_d + out_d - 1),
                roundabout_inner_radius=max(1.5, r_mean - 0.5 * ring.width),
                roundabout_outer_radius=r_mean + 0.5 * ring.width,
                winding_number=ring.winding_number if ring.winding_number != 0 else 1,
            )
        )
        vid += 1

    # 2. Cluster interaction points of non-trivial links (splits, merges, intersection turns/crossings)
    candidate_pts: list[tuple[np.ndarray, NavLink]] = []
    for lk in long_links:
        if lk.kind in (NavLinkKind.ROUNDABOUT_ENTER, NavLinkKind.ROUNDABOUT_EXIT, NavLinkKind.ROUNDABOUT_CIRCULATE):
            continue
        s_a, s_b = by_id[lk.src_id], by_id[lk.dst_id]
        mid = 0.5 * (s_a.samples[-1] + s_b.samples[0])
        is_turn = abs(math.degrees(lk.turning_angle_rad)) > 24.0
        is_branch = (G_dir.out_degree(lk.src_id) >= 2) or (G_dir.in_degree(lk.dst_id) >= 2)
        if is_turn or is_branch or lk.kind in (
            NavLinkKind.SPLIT,
            NavLinkKind.MERGE,
            NavLinkKind.INTERSECTION_TURN_LEFT,
            NavLinkKind.INTERSECTION_TURN_RIGHT,
            NavLinkKind.INTERSECTION_STRAIGHT,
        ):
            candidate_pts.append((mid, lk))

    # Agglomerative spatial clustering of interaction points
    clusters: list[list[tuple[np.ndarray, NavLink]]] = []
    for pt, lk in candidate_pts:
        placed = False
        for cl in clusters:
            c_mean = np.mean([x[0] for x in cl], axis=0)
            if np.linalg.norm(pt - c_mean) <= cluster_radius:
                cl.append((pt, lk))
                placed = True
                break
        if not placed:
            clusters.append([(pt, lk)])

    for cl in clusters:
        pts_arr = np.array([x[0] for x in cl])
        center = pts_arr.mean(axis=0)
        # Skip if already inside a roundabout hub
        if any(np.linalg.norm(center - v.center) < v.radius + 4.0 for v in vertices):
            continue
        lks = [x[1] for x in cl]
        srcs = sorted({lk.src_id for lk in lks})
        dsts = sorted({lk.dst_id for lk in lks})
        all_ids = sorted(set(srcs) | set(dsts))
        in_d, out_d = len(srcs), len(dsts)

        # Measure distinct approach/exit angular sectors to classify T / 4-way / Y / Split / Merge
        angles = []
        for sid in srcs:
            t = by_id[sid].tangents[-1]
            angles.append(math.atan2(t[1], t[0]))
        for did in dsts:
            t = by_id[did].tangents[0]
            angles.append(math.atan2(t[1], t[0]))

        # Group angles into ~35 deg directional arms
        arms: list[float] = []
        for a in sorted(angles):
            if not any(abs((a - b + math.pi) % (2 * math.pi) - math.pi) < math.radians(38.0) for b in arms):
                arms.append(a)
        n_arms = len(arms)
        max_turn = max((abs(math.degrees(lk.turning_angle_rad)) for lk in lks), default=0.0)

        if n_arms >= 4 and max_turn > 45.0:
            vkind = InteractionVertexKind.FOUR_WAY_INTERSECTION if n_arms == 4 else InteractionVertexKind.MULTI_WAY_INTERSECTION
        elif n_arms == 3 and max_turn > 50.0:
            vkind = InteractionVertexKind.T_INTERSECTION
        elif n_arms == 3 and 22.0 < max_turn <= 50.0:
            vkind = InteractionVertexKind.Y_JUNCTION
        elif out_d > in_d:
            vkind = InteractionVertexKind.SPLIT_PANTS
        elif in_d > out_d:
            vkind = InteractionVertexKind.MERGE_PANTS
        elif max_turn > 40.0:
            vkind = InteractionVertexKind.T_INTERSECTION
        else:
            vkind = InteractionVertexKind.CYLINDER

        rad = max(4.5, float(np.linalg.norm(pts_arr - center[None, :], axis=-1).max()) + 3.0)
        conf = float(np.mean([lk.confidence for lk in lks]))
        vertices.append(
            InteractionVertex(
                vertex_id=vid,
                kind=vkind,
                center=center,
                radius=rad,
                incident_string_ids=all_ids,
                in_degree=in_d,
                out_degree=out_d,
                confidence=conf,
                euler_contribution=2 - max(2, in_d + out_d),
            )
        )
        vid += 1

    # 3. Exact Homology / Betti Numbers & Euler Characteristic
    beta_0 = nx.number_connected_components(G_und) if G_und.number_of_nodes() > 0 else 0
    # Each closed S^1 string contributes an explicit intrinsic homology cycle (+1 to beta_1)
    graph_cycles = len(nx.cycle_basis(G_und))
    beta_1 = graph_cycles + len(closed_rings)
    euler_chi = G_und.number_of_nodes() - G_und.number_of_edges()

    braid_c, _ = compute_braid_complexity(lanes)
    willmores = [float(np.mean(s.curvature ** 2) * max(s.arc_length, 1.0)) for s in lanes]
    clothoids = []
    for s in lanes:
        ev = evaluate_bspline(s.control_points, n_samples=32, closed=s.is_closed)
        clothoids.append(float(np.mean(ev["dkappa_ds"] ** 2) * max(s.arc_length, 1.0)))

    obs_frac = float(np.mean([1.0 - s.imagination_score for s in lanes])) if lanes else 0.0
    aug_frac = 1.0 - obs_frac if lanes else 0.0

    n_split = sum(1 for v in vertices if v.kind == InteractionVertexKind.SPLIT_PANTS)
    n_merge = sum(1 for v in vertices if v.kind == InteractionVertexKind.MERGE_PANTS)
    n_cross = sum(
        1
        for v in vertices
        if v.kind
        in (
            InteractionVertexKind.T_INTERSECTION,
            InteractionVertexKind.FOUR_WAY_INTERSECTION,
            InteractionVertexKind.Y_JUNCTION,
            InteractionVertexKind.MULTI_WAY_INTERSECTION,
        )
    )
    max_cp = max((s.chan_paton_multiplicity for s in lanes), default=1)

    summary = StringTheoreticSummary(
        betti_0=int(beta_0),
        betti_1=int(beta_1),
        euler_characteristic=int(euler_chi),
        total_polyakov_action=float(sum(s.polyakov_action for s in lanes)),
        mean_willmore_energy=float(np.mean(willmores)) if willmores else 0.0,
        mean_clothoid_energy=float(np.mean(clothoids)) if clothoids else 0.0,
        n_open_strings=len(lanes) - len(closed_rings),
        n_closed_strings=len(closed_rings),
        n_split_pants=n_split,
        n_merge_pants=n_merge,
        n_crossings=n_cross,
        braid_complexity=int(braid_c),
        max_chan_paton_multiplicity=int(max_cp),
        observable_fraction=float(obs_frac),
        augmented_fraction=float(aug_frac),
    )

    # 4. Calibrated Environment Classification Scores
    envs: dict[str, float] = {k.value: 0.02 for k in EnvironmentKind}
    if len(closed_rings) > 0:
        envs[EnvironmentKind.ROUNDABOUT.value] = float(max(r.confidence for r in closed_rings))
    for v in vertices:
        if v.kind == InteractionVertexKind.FOUR_WAY_INTERSECTION:
            envs[EnvironmentKind.FOUR_WAY_INTERSECTION.value] = max(
                envs[EnvironmentKind.FOUR_WAY_INTERSECTION.value], v.confidence
            )
        elif v.kind == InteractionVertexKind.T_INTERSECTION:
            envs[EnvironmentKind.T_INTERSECTION.value] = max(
                envs[EnvironmentKind.T_INTERSECTION.value], v.confidence
            )
        elif v.kind == InteractionVertexKind.Y_JUNCTION:
            envs[EnvironmentKind.Y_JUNCTION.value] = max(
                envs[EnvironmentKind.Y_JUNCTION.value], v.confidence
            )
        elif v.kind == InteractionVertexKind.SPLIT_PANTS:
            envs[EnvironmentKind.SPLIT_ZONE.value] = max(envs[EnvironmentKind.SPLIT_ZONE.value], v.confidence)
        elif v.kind == InteractionVertexKind.MERGE_PANTS:
            envs[EnvironmentKind.MERGE_ZONE.value] = max(envs[EnvironmentKind.MERGE_ZONE.value], v.confidence)

    if any(s.kind == StringKind.CROSSWALK for s in strings):
        envs[EnvironmentKind.CROSSWALK_ZONE.value] = max(
            s.confidence for s in strings if s.kind == StringKind.CROSSWALK
        )
    if aug_frac > 0.55 and len(lanes) > 0:
        envs[EnvironmentKind.UNMARKED_ROAD.value] = float(np.clip(aug_frac, 0.5, 0.96))
    if max_cp >= 3:
        envs[EnvironmentKind.MULTI_LANE_HIGHWAY.value] = float(np.clip(0.55 + 0.1 * max_cp, 0.6, 0.95))

    max_abs_k = max((float(np.abs(s.curvature).max()) for s in lanes), default=0.0)
    if max_abs_k > 0.022:
        envs[EnvironmentKind.CURVED_CORRIDOR.value] = float(np.clip(0.5 + 8.0 * max_abs_k, 0.55, 0.95))
    elif n_cross == 0 and len(closed_rings) == 0:
        envs[EnvironmentKind.STRAIGHT_CORRIDOR.value] = 0.88

    if (n_cross + len(closed_rings) + n_split + n_merge) >= 2:
        envs[EnvironmentKind.COMPLEX_URBAN.value] = 0.85

    return vertices, summary, envs
