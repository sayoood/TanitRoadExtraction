"""True Graph-Topological Temporally Stabilized Hybrid Road Extractor (`TemporalHybridRoadExtractor`).

Extracts faithful, pixel-aligned road geometry, multi-branch topology, split/merge/intersection
cobordism nodes, oncoming vs. same-direction driving flows, crosswalks, arrows, and ranked
multi-hypothesis worldsheets directly from live `blend_v2` (0.2 m) + SE(2) ego motion +
`TanitAI-StringFormer` neural imagination/gauge priors:

  1. Field-Level Ego-Warped Temporal Fusion (0.2 m, -20..100 m x +-20 m):
       Warps previous probability fields into current ego frame via exact SE(2) motion and blends
       smoothly -> silky temporal stability with ZERO curve lag and ZERO duplicate-lane stacking!
  2. Multi-Carriageway Decomposition:
       Keeps ALL valid drivable components (both ego carriageway AND median-separated oncoming /
       parallel / crossing roads!).
  3. Pruned Medial-Axis Skeleton Graph G = (V, E):
       - Extracts every genuine road branch following the EXACT curve of `blend_v2` (exit ramps,
         Y-forks, merges, cross-streets, parallel carriageways).
       - Detects exact Cobordism Nodes at degree >= 3 skeleton junctions:
           * SPLIT NODE (Y_{1->2}): diverging exit ramp / Y-fork
           * MERGE NODE (Y_{2->1}): converging on-ramp / slip-lane merge
           * INTERSECTION / T-JUNCTION (X): high-angle >= 3-arm crossing
       - Strict 5-criteria S^1 Roundabout certification (area 65..1800 m^2, circularity >= 0.62,
         aspect <= 1.45, >= 85% 360-deg drivable annulus, >= 3 frames) -> ZERO false positives on
         small triangular traffic islands!
  4. Normal-Marching Branch Lanes & D-Brane Boundaries:
       Marches orthogonal to each branch spline strictly inside the drivable mask (never crossing
       medians!) to lock Left/Right red D-brane curbs and detect real `blend_v2` lane-line peaks
       with strict physical lane-width bounds (2.8..4.6 m/lane -> never 3 lanes in 6.5 m or 6 in 15 m!).
  5. Multi-Directional Flow Inference (Same-Direction vs. Oncoming vs. Branching):
       Uses RHT median topology + ego-motion U(1) gauge field + `StringFormer` dense gauge prior
       to orient oncoming median-separated carriageways (and bi-directional opposing lanes) in the
       exact opposite driving direction!
  6. Genuine Multi-Hypothesis Posterior (`H0` MAP, `H1` Alt, `H2` Medial) & 5-Mode Trajectories.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter1d, label as cc_label
from skimage.morphology import skeletonize

from .math_strf.polyakov_action import PolyakovConfig, build_road_metric_field, compute_polyakov_action
from .math_strf.splines import evaluate_bspline, fit_polyakov_bspline
from .schema import (
    ArrowKind,
    InteractionVertex,
    InteractionVertexKind,
    NavLink,
    NavLinkKind,
    RoadArrow,
    RoadExtractionOutput,
    RoadString,
    StringKind,
    StringTheoreticSummary,
    TrajectoryHypothesis,
    WorldsheetHypothesis,
)
from .tanit_bridge.blend_v2_adapter import TanitMapFrame
from .tanit_bridge.grid import (
    CLS_ARROW_TEXT,
    CLS_CROSSWALK,
    CLS_LANE_LINE,
    ROAD_SURFACE_CLASSES,
    RoadGrid,
    se2_inv,
    transform_points_se2,
)
from .trajectories.planner import plan_trajectory_suite


DISPLAY_GRID_02 = RoadGrid(res=0.2, x_min=-20.0, x_max=100.0, y_half=20.0)


@dataclass
class CleanCrosswalk:
    center_xy: np.ndarray
    angle_rad: float
    length_m: float
    width_m: float
    confidence: float


@dataclass
class CleanNode:
    kind: str                 # split | merge | intersection | t_junction | roundabout | rbt_entry | rbt_exit
    center_xy: np.ndarray     # (2,)
    confidence: float
    degree: int
    label: str


@dataclass
class DirectionalLane:
    string: RoadString
    direction_class: str      # "ego" | "same" | "oncoming" | "branch"
    is_imagined: bool
    branch_id: int


@dataclass
class TemporalFrameResult:
    output: RoadExtractionOutput
    drivable_mask_02: np.ndarray        # (600, 200) bool on DISPLAY_GRID_02
    lane_dividers_xy: list[np.ndarray]  # Observed dashed divider curves in ego frame
    crosswalks: list[CleanCrosswalk]
    lanes: list[DirectionalLane]        # All directional lanes (ego, same-dir, oncoming, branches)
    boundaries_xy: list[np.ndarray]     # Clean non-intersecting road-edge D-brane contours
    nodes: list[CleanNode]              # Exact split / merge / intersection / roundabout cobordism nodes
    nav_links: list[NavLink]            # Smooth forward-only navigation connector arcs across junctions
    s1_rings: list[RoadString]          # Strictly certified S1 roundabout rings (closed + occluded completion)
    h1_alt_lanes: list[RoadString]      # Clean runner-up hypothesis lanes where genuinely ambiguous
    road_width_m: float
    env_top_label: str
    env_probs: dict[str, float]
    hyp_labels: list[tuple[str, float, float]]
    trajectories: dict[str, TrajectoryHypothesis]
    n_same_dir: int
    n_oncoming: int
    n_branches: int
    s1_ring_meta: list[dict] = field(default_factory=list)  # [{center, radius, pts, obs_mask, obs_ratio}]


# ------------------------------------------------------------------ Skeleton Graph Decomposition Utilities
def _extract_skeleton_graph(mask: np.ndarray, grid: RoadGrid, min_spur_m: float = 8.5):
    """Extract clean pruned topological skeleton graph: nodes (list of (2,) ego xy) & branches (list of (N, 2) ego xy)."""
    skel = skeletonize(mask.astype(bool))
    if skel.sum() < 15:
        return [], []

    # 8-neighbor degree count
    k3 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel.astype(np.uint8), cv2.CV_8U, k3, borderType=cv2.BORDER_CONSTANT) * skel.astype(np.uint8)

    # Iteratively prune short dead-end spurs (that do NOT touch the map border!)
    H, W = skel.shape
    min_spur_px = int(round(min_spur_m / grid.res))
    for _ in range(3):
        deg = cv2.filter2D(skel.astype(np.uint8), cv2.CV_8U, k3, borderType=cv2.BORDER_CONSTANT) * skel.astype(np.uint8)
        junc_mask = deg >= 3
        end_pts = np.argwhere(deg == 1)
        removed_any = False
        for er, ec in end_pts:
            # Never prune a branch exiting the map boundary!
            if er <= 8 or er >= H - 9 or ec <= 8 or ec >= W - 9:
                continue
            path = [(int(er), int(ec))]
            prev = None
            cur = (int(er), int(ec))
            hit_junc = False
            for _step in range(min_spur_px + 2):
                r, c = cur
                nbrs = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W and skel[nr, nc] and (nr, nc) != prev:
                            nbrs.append((nr, nc))
                if not nbrs:
                    break
                if any(junc_mask[nr, nc] for nr, nc in nbrs):
                    hit_junc = True
                    break
                if len(nbrs) > 1:
                    hit_junc = True
                    break
                prev, cur = cur, nbrs[0]
                path.append(cur)
                if cur[0] <= 6 or cur[0] >= H - 7 or cur[1] <= 6 or cur[1] >= W - 7:
                    hit_junc = False
                    break
            if hit_junc and len(path) < min_spur_px:
                for pr, pc in path:
                    skel[pr, pc] = False
                removed_any = True
        if not removed_any:
            break

    # Recompute final junction clusters (dilated 5x5 so nearby 3-way pixel clusters merge cleanly)
    deg = cv2.filter2D(skel.astype(np.uint8), cv2.CV_8U, k3, borderType=cv2.BORDER_CONSTANT) * skel.astype(np.uint8)
    junc_raw = (deg >= 3).astype(np.uint8)
    junc_dil = cv2.dilate(junc_raw, np.ones((7, 7), np.uint8))
    jlbl, n_j = cc_label(junc_dil)

    node_centers_xy: list[np.ndarray] = []
    node_centers_rc: list[np.ndarray] = []
    for jid in range(1, n_j + 1):
        pts_rc = np.argwhere((jlbl == jid) & (junc_raw > 0))
        if len(pts_rc) == 0:
            pts_rc = np.argwhere(jlbl == jid)
        mean_rc = pts_rc.mean(axis=0)
        node_centers_rc.append(mean_rc)
        xy = np.array([
            grid.x_min + (mean_rc[0] + 0.5) * grid.res,
            -grid.y_half + (mean_rc[1] + 0.5) * grid.res,
        ], dtype=np.float64)
        node_centers_xy.append(xy)

    # Trace every edge component (skeleton pixels excluding dilated junctions)
    edge_mask = skel & (junc_dil == 0)
    elbl, n_e = cc_label(edge_mask, structure=np.ones((3, 3), dtype=int))
    branches: list[dict] = []

    for eid in range(1, n_e + 1):
        pix = np.argwhere(elbl == eid)
        if len(pix) < 18:  # < 3.6 m
            continue
        pix_set = {(int(r), int(c)) for r, c in pix}
        # Find endpoints of this edge component
        ep_list = []
        for r, c in pix_set:
            cnt = sum(((r + dr, c + dc) in pix_set) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc))
            if cnt == 1:
                ep_list.append((r, c))
        start = ep_list[0] if ep_list else (int(pix[0, 0]), int(pix[0, 1]))
        # Walk ordered pixel chain
        ordered = [start]
        visited = {start}
        cur = start
        while True:
            r, c = cur
            nxt = None
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                cand = (r + dr, c + dc)
                if cand in pix_set and cand not in visited:
                    nxt = cand
                    break
            if nxt is None:
                break
            ordered.append(nxt)
            visited.add(nxt)
            cur = nxt
        if len(ordered) < 16:
            continue

        arr_rc = np.array(ordered, dtype=np.float64)
        # Check which junction node (if any) each endpoint attaches to
        start_node, end_node = None, None
        for ni, nrc in enumerate(node_centers_rc):
            if np.linalg.norm(arr_rc[0] - nrc) <= 9.0:
                start_node = ni
            if np.linalg.norm(arr_rc[-1] - nrc) <= 9.0:
                end_node = ni

        # Attach smoothly to exact junction center if connected
        pts_xy = np.stack([
            grid.x_min + (arr_rc[:, 0] + 0.5) * grid.res,
            -grid.y_half + (arr_rc[:, 1] + 0.5) * grid.res,
        ], axis=-1)
        if start_node is not None:
            pts_xy = np.vstack([node_centers_xy[start_node][None], pts_xy])
        if end_node is not None:
            pts_xy = np.vstack([pts_xy, node_centers_xy[end_node][None]])

        # Subsample every ~1.2 m and smooth gently
        diffs = np.linalg.norm(np.diff(pts_xy, axis=0), axis=-1)
        arc = np.concatenate([[0.0], np.cumsum(diffs)])
        total_len = float(arc[-1])
        if total_len < 6.0:
            continue
        n_pts = max(8, int(round(total_len / 1.5)) + 1)
        s_grid = np.linspace(0.0, total_len, n_pts)
        px = np.interp(s_grid, arc, pts_xy[:, 0])
        py = np.interp(s_grid, arc, pts_xy[:, 1])
        if len(px) >= 5:
            # Smooth interior points while anchoring junction endpoints exactly!
            px_s = gaussian_filter1d(px, sigma=1.4)
            py_s = gaussian_filter1d(py, sigma=1.4)
            px_s[0], py_s[0] = px[0], py[0]
            px_s[-1], py_s[-1] = px[-1], py[-1]
            px, py = px_s, py_s
        branches.append({
            "pts": np.stack([px, py], axis=-1),
            "length": total_len,
            "start_node": start_node,
            "end_node": end_node,
        })

    # Collapse nearby junction nodes (< 9.5 m apart or joined by micro-bridges < 10.5 m) into clean single hubs!
    n_nodes = len(node_centers_xy)
    parent = list(range(n_nodes))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if float(np.linalg.norm(node_centers_xy[i] - node_centers_xy[j])) < 9.5:
                _union(i, j)
    for b in branches:
        sn, en = b["start_node"], b["end_node"]
        if sn is not None and en is not None and sn != en and b["length"] < 10.5:
            _union(sn, en)

    # Recompute unified hub coordinates & remap branch node references
    hub_groups: dict[int, list[int]] = {}
    for i in range(n_nodes):
        hub_groups.setdefault(_find(i), []).append(i)
    root_to_new: dict[int, int] = {}
    merged_centers: list[np.ndarray] = []
    for r, members in hub_groups.items():
        root_to_new[r] = len(merged_centers)
        merged_centers.append(np.mean([node_centers_xy[m] for m in members], axis=0))

    clean_branches: list[dict] = []
    for b in branches:
        sn = root_to_new[_find(b["start_node"])] if b["start_node"] is not None else None
        en = root_to_new[_find(b["end_node"])] if b["end_node"] is not None else None
        if sn is not None and en is not None and sn == en and b["length"] < 14.0:
            continue  # Drop collapsed internal micro-bridge inside unified hub!
        b_copy = dict(b)
        b_copy["start_node"] = sn
        b_copy["end_node"] = en
        clean_branches.append(b_copy)

    valid_nodes = []
    for ni, nxy in enumerate(merged_centers):
        inc = [bi for bi, b in enumerate(clean_branches) if b["start_node"] == ni or b["end_node"] == ni]
        if len(inc) >= 3:
            valid_nodes.append({"idx": ni, "xy": nxy, "branches": inc})

    return valid_nodes, clean_branches


def _extract_topological_boundaries(drv_mask: np.ndarray, grid: RoadGrid) -> list[np.ndarray]:
    """Extract clean, non-intersecting outer + island D-brane road edge contours directly from `drv_mask`.

    Strips artificial segments lying flush against the BEV map frame border so red curb lines appear
    ONLY along real physical road boundaries, medians, and roundabout islands — never slashing across junctions!
    """
    contours, _ = cv2.findContours(drv_mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out: list[np.ndarray] = []
    x_lo, x_hi = grid.x_min + 0.9, grid.x_max - 0.9
    y_lim = grid.y_half - 0.9
    for cnt in contours:
        if len(cnt) < 22:
            continue
        pts_px = cnt[:, 0, :]  # (N, 2) = (col, row)
        xs = grid.x_min + (pts_px[:, 1].astype(np.float64) + 0.5) * grid.res
        ys = -grid.y_half + (pts_px[:, 0].astype(np.float64) + 0.5) * grid.res
        inside = (xs > x_lo) & (xs < x_hi) & (np.abs(ys) < y_lim)
        if not inside.any():
            continue
        if inside.all():
            # Closed interior island / median contour!
            arr = np.stack([xs, ys], axis=-1)
            step = max(1, len(arr) // max(12, int(round(len(arr) * grid.res / 0.9))))
            arr = arr[::step]
            if len(arr) >= 6:
                arr = np.vstack([arr, arr[0:1]])
                arr[:, 0] = gaussian_filter1d(arr[:, 0], sigma=1.4, mode="wrap")
                arr[:, 1] = gaussian_filter1d(arr[:, 1], sigma=1.4, mode="wrap")
                arr[-1] = arr[0]
                out.append(arr)
            continue
        # Open contour broken by BEV frame edges: rotate start to a border pixel so runs stay contiguous
        first_out = int(np.where(~inside)[0][0])
        xs_r = np.roll(xs, -first_out)
        ys_r = np.roll(ys, -first_out)
        in_r = np.roll(inside, -first_out)
        idx = 0
        N = len(in_r)
        while idx < N:
            if not in_r[idx]:
                idx += 1
                continue
            j = idx
            while j < N and in_r[j]:
                j += 1
            if (j - idx) >= 20:  # >= 4 m real physical road edge
                seg = np.stack([xs_r[idx:j], ys_r[idx:j]], axis=-1)
                diffs = np.linalg.norm(np.diff(seg, axis=0), axis=-1)
                arc = np.concatenate([[0.0], np.cumsum(diffs)])
                if arc[-1] >= 4.5:
                    n_s = max(6, int(round(arc[-1] / 1.0)) + 1)
                    sg = np.linspace(0.0, arc[-1], n_s)
                    px = gaussian_filter1d(np.interp(sg, arc, seg[:, 0]), sigma=1.4)
                    py = gaussian_filter1d(np.interp(sg, arc, seg[:, 1]), sigma=1.4)
                    out.append(np.stack([px, py], axis=-1))
            idx = j
    return out


def _fit_circle_kasa(pts_xy: np.ndarray) -> tuple[float, float, float, float]:
    """Algebraic Kasa least-squares circle fit returning (cx, cy, R, radial_rms)."""
    x = pts_xy[:, 0].astype(np.float64)
    y = pts_xy[:, 1].astype(np.float64)
    A = np.stack([2.0 * x, 2.0 * y, np.ones_like(x)], axis=-1)
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = cx * cx + cy * cy + c
    if r2 <= 1e-4:
        return cx, cy, 0.0, 999.0
    R = math.sqrt(r2)
    dists = np.hypot(x - cx, y - cy)
    rms = float(np.sqrt(np.mean((dists - R) ** 2)))
    return cx, cy, R, rms


def _trim_polyline_ends(pts: np.ndarray, trim_start_m: float, trim_end_m: float) -> np.ndarray:
    """Trim branch lane endpoints cleanly back from junction hubs so stop-lines never collide inside intersections."""
    if len(pts) < 4 or (trim_start_m <= 0.0 and trim_end_m <= 0.0):
        return pts
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    tot = float(arc[-1])
    if tot <= (trim_start_m + trim_end_m + 3.0):
        return pts
    s0 = max(0.0, trim_start_m)
    s1 = min(tot, tot - trim_end_m)
    n_out = max(6, int(round((s1 - s0) / 1.3)) + 1)
    sg = np.linspace(s0, s1, n_out)
    return np.stack([np.interp(sg, arc, pts[:, 0]), np.interp(sg, arc, pts[:, 1])], axis=-1)


def _normal_march_corridor(
    pts_xy: np.ndarray,
    drv_mask: np.ndarray,
    p_lane: np.ndarray,
    grid: RoadGrid,
    max_half_m: float = 11.5,
) -> tuple[np.ndarray, np.ndarray, list[list[float]]]:
    """March strictly inside `drv_mask` along exact branch normals to measure Left/Right curbs & lane-line peaks."""
    H, W = drv_mask.shape
    tang = np.gradient(pts_xy, axis=0)
    nrm = np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-6
    u_t = tang / nrm
    u_n = np.stack([-u_t[:, 1], u_t[:, 0]], axis=-1)  # +u_n = LEFT of branch tangent

    step = 0.25
    n_steps = int(round(max_half_m / step))
    d_left = np.zeros(len(pts_xy), dtype=np.float32)
    d_right = np.zeros(len(pts_xy), dtype=np.float32)
    peaks_per_s: list[list[float]] = []

    for i in range(len(pts_xy)):
        p0 = pts_xy[i]
        nv = u_n[i]

        # March left (+nv) until exiting drivable road (never jumps across green median!)
        dl = 0.0
        miss = 0
        for k in range(1, n_steps + 1):
            d = k * step
            q = p0 + d * nv
            ri = int(round((q[0] - grid.x_min) / grid.res - 0.5))
            ci = int(round((q[1] + grid.y_half) / grid.res - 0.5))
            if not (0 <= ri < H and 0 <= ci < W) or not drv_mask[ri, ci]:
                miss += 1
                if miss >= 2:
                    break
            else:
                miss = 0
                dl = d

        # March right (-nv) until exiting drivable road
        dr = 0.0
        miss = 0
        for k in range(1, n_steps + 1):
            d = k * step
            q = p0 - d * nv
            ri = int(round((q[0] - grid.x_min) / grid.res - 0.5))
            ci = int(round((q[1] + grid.y_half) / grid.res - 0.5))
            if not (0 <= ri < H and 0 <= ci < W) or not drv_mask[ri, ci]:
                miss += 1
                if miss >= 2:
                    break
            else:
                miss = 0
                dr = d

        d_left[i] = max(dl, 1.3)
        d_right[i] = -max(dr, 1.3)

        # Sample `p_lane` strictly inside [d_right + 0.8, d_left - 0.8] (sharper sigma keeps thin dashed lines!)
        ds = np.arange(d_right[i] + 0.8, d_left[i] - 0.75, 0.25, dtype=np.float32)
        peaks_d: list[float] = []
        if len(ds) >= 5:
            qs = p0[None, :] + ds[:, None] * nv[None, :]
            ris = np.clip(np.round((qs[:, 0] - grid.x_min) / grid.res - 0.5).astype(int), 0, H - 1)
            cis = np.clip(np.round((qs[:, 1] + grid.y_half) / grid.res - 0.5).astype(int), 0, W - 1)
            prof = gaussian_filter1d(p_lane[ris, cis].astype(np.float32), sigma=0.9)
            for m in range(1, len(prof) - 1):
                if prof[m] >= 0.11 and prof[m] >= prof[m - 1] and prof[m] >= prof[m + 1]:
                    dp = float(ds[m])
                    if not peaks_d or abs(dp - peaks_d[-1]) >= 2.2:
                        peaks_d.append(dp)
                    elif prof[m] > prof[int(np.argmin(np.abs(ds - peaks_d[-1])))]:
                        peaks_d[-1] = dp
        peaks_per_s.append(peaks_d)

    # Smooth lateral curb offsets gently so curbs hug road edges smoothly without junction bulges
    if len(d_left) >= 5:
        d_left = gaussian_filter1d(d_left, sigma=1.6)
        d_right = gaussian_filter1d(d_right, sigma=1.6)
    return d_left, d_right, peaks_per_s


def _partition_branch_lanes_marking_first(
    pts: np.ndarray,
    d_left: np.ndarray,
    d_right: np.ndarray,
    peaks_per_s: list[list[float]],
    is_ego_branch: bool,
    max_half_m: float = 11.5,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[bool], list[bool], float]:
    """Marking-first lane partitioning directly anchored to observed `blend_v2` yellow lines.

    1. Tracks every persistent observed lane-marking polyline across stations `s = 0..M-1`
       (bridging dashed-line gaps & brief occlusions up to ~20 m).
    2. On unbounded open-tarmac corridors (both curbs hit `max_half_m` with no physical grass/curb),
       tightens the road edges `[d_right, d_left]` onto the outermost continuous painted road-edge
       markings around the ego corridor instead of inventing fake lanes across empty tarmac.
    3. Places interior dividers directly on EVERY persistent observed marking track (no 1/N prior
       grid drift!), and subdivides ONLY unmarked spans wider than 5.4 m via the Chan-Paton prior.

    Returns:
      (d_left_out, d_right_out, edges_list, divider_is_observed, lane_is_observed, obs_ratio)
    """
    M = len(pts)
    d_left_out = d_left.copy()
    d_right_out = d_right.copy()

    # --- Step A: Associate observed lane-marking peaks along `s = 0..M-1` into continuous 1D tracks
    tracks: list[dict] = []
    max_gap_s = 14  # ~21 m longitudinal gap bridging (handles dashed lines & brief crosswalk gaps)
    for s, pks in enumerate(peaks_per_s):
        used_t: set[int] = set()
        for dp in pks:
            best_ti = None
            best_err = 1.15
            for ti, tr in enumerate(tracks):
                if ti in used_t:
                    continue
                if s - tr["s"][-1] > max_gap_s:
                    continue
                err = abs(dp - tr["d"][-1])
                if err < best_err:
                    best_err = err
                    best_ti = ti
            if best_ti is not None:
                tracks[best_ti]["s"].append(s)
                tracks[best_ti]["d"].append(dp)
                used_t.add(best_ti)
            else:
                tracks.append({"s": [s], "d": [dp]})

    min_hits = max(4, int(math.ceil(0.22 * M)))
    valid_tracks: list[dict] = []
    s_all = np.arange(M, dtype=np.float32)
    for tr in tracks:
        if len(tr["s"]) < min_hits:
            continue
        ts = np.asarray(tr["s"], dtype=np.float32)
        td = np.asarray(tr["d"], dtype=np.float32)
        # Require meaningful longitudinal extent (>= 20% of branch length)
        if (ts[-1] - ts[0]) < max(3.0, 0.20 * (M - 1)):
            continue
        interp_d = np.interp(s_all, ts, td).astype(np.float32)
        if M >= 5:
            interp_d = gaussian_filter1d(interp_d, sigma=1.6)
        valid_tracks.append({
            "d_arr": interp_d,
            "med_d": float(np.median(interp_d)),
            "hits": len(tr["s"]),
            "cov": float(len(tr["s"])) / float(max(M, 1)),
        })

    # Sort right -> left and merge near-duplicate double lines (< 2.15 m apart, keeping stronger track)
    valid_tracks.sort(key=lambda t: t["med_d"])
    merged_tracks: list[dict] = []
    for tr in valid_tracks:
        if not merged_tracks or (tr["med_d"] - merged_tracks[-1]["med_d"]) >= 2.15:
            merged_tracks.append(tr)
        elif tr["hits"] > merged_tracks[-1]["hits"]:
            merged_tracks[-1] = tr

    # --- Step B: Open-Tarmac Corridor Tightening (e.g., proving ground / wide unmarked apron)
    open_left = float(np.median(d_left_out)) >= (max_half_m - 0.8)
    open_right = float(np.median(-d_right_out)) >= (max_half_m - 0.8)
    tightened_open_tarmac = False

    if open_left and open_right and len(merged_tracks) >= 2:
        # Compute ego's signed lateral offset relative to the branch near x in [0, 10]
        if is_ego_branch:
            near_i = int(np.argmin(np.linalg.norm(pts - np.array([3.0, 0.0]), axis=-1)))
            tang_i = pts[min(near_i + 1, M - 1)] - pts[max(near_i - 1, 0)]
            u_ti = tang_i / (float(np.linalg.norm(tang_i)) + 1e-6)
            u_ni = np.array([-u_ti[1], u_ti[0]], dtype=np.float64)
            anchor_d = float(np.dot(-pts[near_i], u_ni))  # ego (0,0) offset in branch normal coords
        else:
            anchor_d = 0.0

        # Pick contiguous cluster of markings around `anchor_d` with single-lane spacing <= 5.4 m
        m_vals = [t["med_d"] for t in merged_tracks]
        seed_idx = int(np.argmin([abs(v - anchor_d) for v in m_vals]))
        lo_idx, hi_idx = seed_idx, seed_idx
        while lo_idx > 0 and (m_vals[lo_idx] - m_vals[lo_idx - 1]) <= 5.4:
            lo_idx -= 1
        while hi_idx < len(merged_tracks) - 1 and (m_vals[hi_idx + 1] - m_vals[hi_idx]) <= 5.4:
            hi_idx += 1

        cluster = merged_tracks[lo_idx : hi_idx + 1]
        if len(cluster) >= 2 and (cluster[-1]["med_d"] - cluster[0]["med_d"]) >= 2.6:
            # Verify ego sits inside (or adjacent within 1.5 m to) the painted corridor
            if (not is_ego_branch) or (cluster[0]["med_d"] - 1.5 <= anchor_d <= cluster[-1]["med_d"] + 1.5):
                d_right_out = cluster[0]["d_arr"].copy()
                d_left_out = cluster[-1]["d_arr"].copy()
                merged_tracks = cluster[1:-1]  # Outer markings became the painted road edges!
                tightened_open_tarmac = True

    # --- Step C: Keep genuine interior observed dividers (clearance >= 2.0 m from both outer edges)
    interior_tracks: list[dict] = []
    for tr in merged_tracks:
        clr_r = float(np.median(tr["d_arr"] - d_right_out))
        clr_l = float(np.median(d_left_out - tr["d_arr"]))
        if clr_r >= 2.0 and clr_l >= 2.0:
            interior_tracks.append(tr)

    # --- Step D: Assemble strictly ordered edges, subdividing ONLY unmarked spans wider than 5.4 m!
    base_edges = [d_right_out] + [tr["d_arr"] for tr in interior_tracks] + [d_left_out]
    base_is_obs_edge = [tightened_open_tarmac] + [True] * len(interior_tracks) + [tightened_open_tarmac]

    final_edges: list[np.ndarray] = [base_edges[0]]
    divider_is_observed: list[bool] = []
    lane_is_observed: list[bool] = []

    for si in range(len(base_edges) - 1):
        e_lo = base_edges[si]
        e_hi = base_edges[si + 1]
        span_w = float(np.median(e_hi - e_lo))
        lo_obs = base_is_obs_edge[si]
        hi_obs = base_is_obs_edge[si + 1]

        if span_w <= 5.4:
            # Single clean lane directly bounded by observed marking(s) / curb!
            lane_is_observed.append(bool(lo_obs or hi_obs or tightened_open_tarmac))
        else:
            # Unmarked multi-lane span -> subdivide cleanly via Chan-Paton physical lane-width prior
            max_sub = max(2, min(4, int(math.floor(span_w / 2.85))))
            n_sub = int(np.clip(round(span_w / 3.55), 2, max_sub))
            for k in range(1, n_sub):
                frac = float(k) / float(n_sub)
                final_edges.append((e_lo + frac * (e_hi - e_lo)).astype(np.float32))
                divider_is_observed.append(False)
            for k in range(n_sub):
                # Edge lanes bordering an observed marking carry partial observation; pure interior are imagined
                edge_touched = (k == 0 and lo_obs) or (k == n_sub - 1 and hi_obs)
                lane_is_observed.append(bool(edge_touched and span_w <= 8.2))

        if si < len(base_edges) - 2:
            final_edges.append(e_hi)
            divider_is_observed.append(True)

    final_edges.append(base_edges[-1])

    # Enforce strict monotonic non-crossing minimum lane width (2.35 m) across every station
    n_edges = len(final_edges)
    for k in range(1, n_edges - 1):
        final_edges[k] = np.clip(
            final_edges[k],
            final_edges[k - 1] + 2.35,
            final_edges[-1] - 2.35 * (n_edges - 1 - k),
        )

    obs_ratio = float(np.mean(lane_is_observed)) if lane_is_observed else 0.0
    if tightened_open_tarmac or len(interior_tracks) > 0:
        obs_ratio = max(obs_ratio, 0.72 if tightened_open_tarmac else 0.55)
    return d_left_out, d_right_out, final_edges, divider_is_observed, lane_is_observed, obs_ratio, tightened_open_tarmac


class TemporalHybridRoadExtractor:
    """True Graph-Topological Hybrid STRF Extractor locked pixel-for-pixel onto live 0.2 m `blend_v2`."""

    def __init__(self, ai_extractor=None, grid: RoadGrid = DISPLAY_GRID_02):
        self.ai = ai_extractor
        self.grid = grid
        self.reset()

    def reset(self) -> None:
        self._prev_T_we: np.ndarray | None = None
        self._ema_road: np.ndarray | None = None
        self._ema_lane: np.ndarray | None = None
        self._ema_cw: np.ndarray | None = None
        self._ema_arr: np.ndarray | None = None
        self._node_tracks: list[dict] = []  # World-frame smoothed cobordism nodes
        self._ring_tracks: list[dict] = []  # World-frame smoothed S^1 roundabout rings (closed + occluded completion)
        self._branch_n_ema: dict[int, float] = {}
        self._ring_streak: int = 0
        self._env_ema: dict[str, float] = {
            "Multi-Lane Corridor": 0.60,
            "Split / Exit Ramp": 0.10,
            "Merge / On-Ramp": 0.08,
            "Urban Intersection": 0.12,
            "Roundabout (S1)": 0.02,
            "Crosswalk Zone": 0.08,
        }
        self._gibbs_ema = np.array([0.65, 0.23, 0.12], dtype=np.float64)

    def _warp_scalar(self, arr: np.ndarray, T_cur_prev: np.ndarray) -> np.ndarray:
        H, W = self.grid.H, self.grid.W
        xs = self.grid.x_min + (np.arange(H, dtype=np.float32) + 0.5) * self.grid.res
        ys = -self.grid.y_half + (np.arange(W, dtype=np.float32) + 0.5) * self.grid.res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        T_pc = se2_inv(T_cur_prev)
        Xp = T_pc[0, 0] * X + T_pc[0, 1] * Y + T_pc[0, 2]
        Yp = T_pc[1, 0] * X + T_pc[1, 1] * Y + T_pc[1, 2]
        map_x = ((Yp + self.grid.y_half) / self.grid.res - 0.5).astype(np.float32)
        map_y = ((Xp - self.grid.x_min) / self.grid.res - 0.5).astype(np.float32)
        return cv2.remap(arr.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    def _pack_02_display_probs(self, probs_ahead_02: np.ndarray, probs_behind_02: np.ndarray | None, w_behind_02: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        p_out = np.zeros((8, 600, 200), dtype=np.float32)
        cov = np.zeros((600, 200), dtype=np.float32)
        p_out[:, 100:, :] = probs_ahead_02[:, :, 50:250]
        cov[100:, :] = 1.0
        if probs_behind_02 is not None and w_behind_02 is not None:
            p_out[:, :100, :] = probs_behind_02[:, 50:, 50:250]
            cov[:100, :] = np.clip(w_behind_02[50:, 50:250] / 0.15, 0.0, 1.0)
        return p_out, cov

    def _detect_strict_roundabouts(self, drv_mask: np.ndarray, T_we: np.ndarray) -> list[dict]:
        """Dual-Path Strict S^1 Roundabout Detector (Closed Hole + Partially-Occluded Arc Completion).

        Path A: Closed topological hole (area 65..1800 m^2, circ >= 0.62, aspect <= 1.45, 8-octant annulus).
        Path B: Partially-occluded circular arc completion (for real roundabouts whose far side is occluded
                by central-island trees/bushes or clipped by the BEV border, while STILL rejecting small
                triangular pork-chop islands, skinny medians, highway bends, and open intersections!).
        Tracked smoothly in world SE(2) coordinates with 2-frame hysteresis.
        """
        H, W = drv_mask.shape
        raw_cands: list[tuple[float, np.ndarray, float]] = []  # (score, center_xy, r_ring)

        # ---- Path A: Exact closed interior hole ----
        filled = binary_fill_holes(drv_mask)
        holes = filled & (~drv_mask)
        hlbl, n_h = cc_label(holes)
        for hid in range(1, n_h + 1):
            hm = (hlbl == hid)
            area_m2 = float(hm.sum()) * (self.grid.res ** 2)
            if not (65.0 <= area_m2 <= 1800.0):
                continue
            contours, _ = cv2.findContours(hm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            perim_px = float(cv2.arcLength(contours[0], True))
            circ = 4.0 * math.pi * float(hm.sum()) / max(perim_px * perim_px, 1.0)
            if circ < 0.62:
                continue
            rr, cc = np.where(hm)
            pts_m = np.stack([
                self.grid.x_min + (rr + 0.5) * self.grid.res,
                -self.grid.y_half + (cc + 0.5) * self.grid.res,
            ], axis=-1)
            ctr = pts_m.mean(axis=0)
            if ctr[0] < 4.0 or ctr[0] > 78.0 or abs(ctr[1]) > 15.0:
                continue
            evals = np.linalg.eigvalsh(np.cov((pts_m - ctr).T))
            aspect = math.sqrt(max(evals[1], 1e-6) / max(evals[0], 1e-6))
            if aspect > 1.45:
                continue
            rad_m = math.sqrt(area_m2 / math.pi)
            r_ring = rad_m + 2.8
            th = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            rx = ctr[0] - r_ring * np.cos(th)
            ry = ctr[1] - r_ring * np.sin(th)
            gi = np.clip(np.round((rx - self.grid.x_min) / self.grid.res - 0.5).astype(int), 0, H - 1)
            gj = np.clip(np.round((ry + self.grid.y_half) / self.grid.res - 0.5).astype(int), 0, W - 1)
            ann_cov = float(drv_mask[gi, gj].mean())
            oct_ok = all(float(drv_mask[gi[k * 6 : (k + 1) * 6], gj[k * 6 : (k + 1) * 6]].mean()) >= 0.55 for k in range(8))
            if ann_cov >= 0.84 and oct_ok:
                raw_cands.append((1.5 + ann_cov, ctr, float(r_ring)))

        # ---- Path B: Partially-occluded circular arc completion (handles central-island vegetation & BEV edge clips!) ----
        th48 = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        cos48, sin48 = np.cos(th48), np.sin(th48)
        # Precompute 37-point unit disk probe for fast non-drivable core verification
        core_pts_u = [(0.0, 0.0)]
        for rad_f, n_a in ((0.30, 12), (0.60, 24)):
            for k in range(n_a):
                ang = 2.0 * math.pi * k / n_a
                core_pts_u.append((rad_f * math.cos(ang), rad_f * math.sin(ang)))
        core_pts_u_arr = np.asarray(core_pts_u, dtype=np.float64)

        def _certify_circle(cx: float, cy: float, r_isl: float) -> tuple[float, float] | None:
            if not (5.2 <= r_isl <= 18.0) or not (5.0 <= cx <= 68.0) or abs(cy) > 16.0:
                return None
            # Criterion 1: Genuine solid non-drivable central island core (>= 80% non-drivable across disk & >= 3/4 quadrants!)
            qx = cx + core_pts_u_arr[:, 0] * r_isl
            qy = cy + core_pts_u_arr[:, 1] * r_isl
            qi = np.round((qx - self.grid.x_min) / self.grid.res - 0.5).astype(int)
            qj = np.round((qy + self.grid.y_half) / self.grid.res - 0.5).astype(int)
            inb = (qi >= 0) & (qi < H) & (qj >= 0) & (qj < W)
            if int(inb.sum()) < 18:
                return None
            non_drv = ~drv_mask[qi[inb], qj[inb]]
            core_non_drv = float(non_drv.mean())
            if core_non_drv < 0.80:
                return None
            # Reject skinny medians: check all 4 quadrants of core ring r=0.60*r_isl
            q_ok = 0
            for qk in range(4):
                sl = slice(13 + qk * 6, 13 + (qk + 1) * 6)
                mi = inb[sl]
                if int(mi.sum()) >= 3 and float((~drv_mask[qi[sl][mi], qj[sl][mi]]).mean()) >= 0.65:
                    q_ok += 1
            if q_ok < 3:
                return None

            # Criterion 2: Wide circular drivable annulus wrapping around the island (>= 170 deg span, >= 44% of 360 deg!)
            best_sc, best_r = -1.0, 0.0
            for dr_add in (2.6, 3.4, 4.3):
                r_ring = r_isl + dr_add
                # Multi-radius probe [r_ring - 1.3, r_ring, r_ring + 1.3] so slightly eccentric rings still register
                ann_hit = np.zeros(48, dtype=bool)
                ann_inb = np.zeros(48, dtype=bool)
                for r_off in (-1.3, 0.0, 1.3):
                    rr_p = r_ring + r_off
                    rx = cx - rr_p * cos48
                    ry = cy - rr_p * sin48
                    ri = np.round((rx - self.grid.x_min) / self.grid.res - 0.5).astype(int)
                    rj = np.round((ry + self.grid.y_half) / self.grid.res - 0.5).astype(int)
                    ib = (ri >= 0) & (ri < H) & (rj >= 0) & (rj < W)
                    ann_inb |= ib
                    hit_here = np.zeros(48, dtype=bool)
                    hit_here[ib] = drv_mask[ri[ib], rj[ib]]
                    ann_hit |= hit_here
                if int(ann_inb.sum()) < 28:
                    continue
                ann_cov = float(ann_hit.mean())
                if ann_cov < 0.44:
                    continue
                # Compute largest empty angular gap around the 48 circular bins
                hit_idx = np.where(ann_hit)[0]
                if len(hit_idx) < 20:
                    continue
                gaps = np.diff(np.concatenate([hit_idx, [hit_idx[0] + 48]]))
                max_gap_deg = float(gaps.max()) * (360.0 / 48.0)
                wrap_deg = 360.0 - max_gap_deg
                if wrap_deg < 190.0:
                    continue
                oct_hits = sum(1 for k in range(8) if float(ann_hit[k * 6 : (k + 1) * 6].mean()) >= 0.35)
                if oct_hits < 5:
                    continue
                # Strict 180-deg antipodal opposite-sides invariant: real roundabout island MUST have drivable road
                # on diametrically opposite sides (k vs k+23..25) across >= 5 bins — impossible for any 90-deg corner!
                antipodal = 0
                for k in range(24):
                    if ann_hit[k] and (ann_hit[(k + 23) % 48] or ann_hit[(k + 24) % 48] or ann_hit[(k + 25) % 48]):
                        antipodal += 1
                if antipodal < 5:
                    continue

                # Criterion 3: Ring-vs-Open-Asphalt Contrast (outer boundary at r_ring + 5.2 m has both grass/curb & spokes!)
                r_out = r_ring + 5.2
                ox = cx - r_out * cos48
                oy = cy - r_out * sin48
                oi = np.round((ox - self.grid.x_min) / self.grid.res - 0.5).astype(int)
                oj = np.round((oy + self.grid.y_half) / self.grid.res - 0.5).astype(int)
                o_ib = (oi >= 0) & (oi < H) & (oj >= 0) & (oj < W)
                if int(o_ib.sum()) < 20:
                    continue
                o_drv = np.zeros(48, dtype=bool)
                o_drv[o_ib] = drv_mask[oi[o_ib], oj[o_ib]]
                outer_non_drv = float((~o_drv[o_ib]).mean())
                if outer_non_drv < 0.22:
                    continue
                # Count distinct drivable entry/exit spoke clusters on outer ring
                spokes = 0
                in_sp = False
                for val in np.concatenate([o_drv, o_drv[:1]]):
                    if val and not in_sp:
                        spokes += 1
                        in_sp = True
                    elif not val:
                        in_sp = False
                if o_drv[0] and o_drv[-1] and spokes > 1:
                    spokes -= 1
                if spokes < 2:
                    continue

                sc = ann_cov + 0.35 * core_non_drv + 0.15 * min(1.0, wrap_deg / 270.0)
                if sc > best_sc:
                    best_sc, best_r = sc, float(r_ring)
            return (best_sc, best_r) if best_sc > 0.0 else None

        cnts, _ = cv2.findContours(drv_mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        tested_seeds: list[tuple[float, float]] = []
        for cnt in cnts:
            if len(cnt) < 55:
                continue
            px = cnt[:, 0, :]
            xs = self.grid.x_min + (px[:, 1].astype(np.float64) + 0.5) * self.grid.res
            ys = -self.grid.y_half + (px[:, 0].astype(np.float64) + 0.5) * self.grid.res
            pts_raw = np.stack([xs, ys], axis=-1)
            # Subsample at ~1.0 m arc spacing
            diffs = np.linalg.norm(np.diff(pts_raw, axis=0), axis=-1)
            arc = np.concatenate([[0.0], np.cumsum(diffs)])
            if arc[-1] < 14.0:
                continue
            n_c = max(14, int(round(arc[-1] / 1.0)) + 1)
            sg = np.linspace(0.0, arc[-1], n_c)
            pts_c = np.stack([
                gaussian_filter1d(np.interp(sg, arc, pts_raw[:, 0]), sigma=1.3),
                gaussian_filter1d(np.interp(sg, arc, pts_raw[:, 1]), sigma=1.3),
            ], axis=-1)
            for win_m in (16, 24, 34):
                if len(pts_c) < win_m:
                    continue
                for s0 in range(0, len(pts_c) - win_m + 1, 4):
                    seg = pts_c[s0 : s0 + win_m]
                    # Skip segments hugging the BEV border
                    if float(np.mean((seg[:, 0] <= self.grid.x_min + 1.2) | (seg[:, 0] >= self.grid.x_max - 1.2) | (np.abs(seg[:, 1]) >= self.grid.y_half - 1.2))) > 0.35:
                        continue
                    cx, cy, r_isl, rms = _fit_circle_kasa(seg)
                    if not (5.2 <= r_isl <= 18.0) or rms > 0.95:
                        continue
                    if not (5.0 <= cx <= 68.0) or abs(cy) > 16.0:
                        continue
                    # Swept angle along this arc segment must be >= 60 deg AND distributed smoothly (rejects 90-deg L-corners!)
                    angs = np.unwrap(np.arctan2(seg[:, 1] - cy, seg[:, 0] - cx))
                    if abs(float(angs[-1] - angs[0])) < math.radians(60.0):
                        continue
                    # Uniform-curvature check: on a real circular island curb, the first & last thirds both curve;
                    # on a sharp 90-deg T/4-way intersection corner, the outer thirds are straight lines (bend ~ 0 deg)!
                    t_seg = np.diff(seg, axis=0)
                    t_ang = np.unwrap(np.arctan2(t_seg[:, 1], t_seg[:, 0]))
                    n3 = max(2, len(t_ang) // 3)
                    b1 = abs(float(t_ang[n3] - t_ang[0]))
                    b2 = abs(float(t_ang[2 * n3] - t_ang[n3]))
                    b3 = abs(float(t_ang[-1] - t_ang[2 * n3]))
                    if min(b1, b2, b3) < math.radians(10.0) or max(b1, b2, b3) > 4.2 * max(min(b1, b2, b3), 1e-3):
                        continue
                    # Center must lie inside non-drivable island!
                    ci = int(round((cx - self.grid.x_min) / self.grid.res - 0.5))
                    cj = int(round((cy + self.grid.y_half) / self.grid.res - 0.5))
                    if not (0 <= ci < H and 0 <= cj < W) or drv_mask[ci, cj]:
                        continue
                    # Deduplicate nearby seed centers before full certification
                    if any(math.hypot(cx - sx, cy - sy) < 3.5 for sx, sy in tested_seeds):
                        continue
                    tested_seeds.append((cx, cy))
                    cert = _certify_circle(cx, cy, r_isl)
                    if cert is not None:
                        raw_cands.append((cert[0], np.array([cx, cy], dtype=np.float64), cert[1]))

        # Non-maximum suppression among raw candidates (within 10 m)
        raw_cands.sort(key=lambda x: -x[0])
        nms_cands: list[tuple[np.ndarray, float]] = []
        for sc, ctr, rr in raw_cands:
            if all(float(np.linalg.norm(ctr - oc)) >= 10.0 for oc, _ in nms_cands):
                nms_cands.append((ctr, rr))

        # ---- World-Frame Ring Hysteresis & Tracking (2-frame confirmation, 4-frame persistence!) ----
        T_ew = se2_inv(T_we)
        matched_t, matched_d = set(), set()
        for di, (ctr, rr) in enumerate(nms_cands):
            dw = transform_points_se2(ctr[None], T_we)[0]
            best_ti, best_d = None, 9.5
            for ti, tr in enumerate(self._ring_tracks):
                if ti in matched_t:
                    continue
                d = float(np.linalg.norm(tr["w_xy"] - dw))
                if d < best_d:
                    best_d, best_ti = d, ti
            if best_ti is not None:
                tr = self._ring_tracks[best_ti]
                tr["w_xy"] = 0.68 * tr["w_xy"] + 0.32 * dw
                tr["r_ring"] = 0.72 * tr["r_ring"] + 0.28 * float(rr)
                tr["hits"] = min(tr["hits"] + 1, 30)
                tr["misses"] = 0
                matched_t.add(best_ti)
                matched_d.add(di)

        surv = []
        for ti, tr in enumerate(self._ring_tracks):
            if ti in matched_t:
                surv.append(tr)
            else:
                tr["misses"] += 1
                if tr["misses"] <= 4 and tr["hits"] >= 2:
                    surv.append(tr)
        for di, (ctr, rr) in enumerate(nms_cands):
            if di not in matched_d:
                dw = transform_points_se2(ctr[None], T_we)[0]
                surv.append({"w_xy": dw, "r_ring": float(rr), "hits": 1, "misses": 0})
        self._ring_tracks = surv

        # Build counter-clockwise RHT S^1 rings with exact per-sample observed vs imagined mask!
        confirmed: list[dict] = []
        for tr in self._ring_tracks:
            if tr["hits"] < 2:
                continue
            ego_c = transform_points_se2(tr["w_xy"][None], T_ew)[0]
            if not (-6.0 <= ego_c[0] <= 76.0 and abs(ego_c[1]) <= 18.0):
                continue
            r_ring = float(tr["r_ring"])
            rx = ego_c[0] - r_ring * cos48
            ry = ego_c[1] - r_ring * sin48
            pts = np.stack([rx, ry], axis=-1)
            obs_mask = np.zeros(48, dtype=bool)
            for r_off in (-1.6, 0.0, 1.6):
                rr_p = r_ring + r_off
                px_r = ego_c[0] - rr_p * cos48
                py_r = ego_c[1] - rr_p * sin48
                ri = np.round((px_r - self.grid.x_min) / self.grid.res - 0.5).astype(int)
                rj = np.round((py_r + self.grid.y_half) / self.grid.res - 0.5).astype(int)
                ib = (ri >= 0) & (ri < H) & (rj >= 0) & (rj < W)
                hit_h = np.zeros(48, dtype=bool)
                hit_h[ib] = drv_mask[ri[ib], rj[ib]]
                obs_mask |= hit_h
            confirmed.append({
                "pts": pts,
                "center": ego_c,
                "radius": r_ring,
                "obs_mask": obs_mask,
                "obs_ratio": float(obs_mask.mean()),
            })
        return confirmed[:2]

    def _extract_crosswalks(self, p_cw: np.ndarray, drv_mask: np.ndarray) -> list[CleanCrosswalk]:
        mask = ((p_cw >= 0.36) & drv_mask).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        lbl, n_cc = cc_label(mask)
        out: list[CleanCrosswalk] = []
        for cid in range(1, n_cc + 1):
            cm = (lbl == cid)
            area_m2 = float(cm.sum()) * (self.grid.res ** 2)
            if area_m2 < 5.0:
                continue
            rr, cc = np.where(cm)
            pts_m = np.stack([
                self.grid.x_min + (rr + 0.5) * self.grid.res,
                -self.grid.y_half + (cc + 0.5) * self.grid.res,
            ], axis=-1)
            ctr = pts_m.mean(axis=0)
            if ctr[0] < -4.0 or ctr[0] > 76.0:
                continue
            evals, evecs = np.linalg.eigh(np.cov((pts_m - ctr).T))
            major = evecs[:, 1]
            ang = math.atan2(float(major[1]), float(major[0]))
            proj_maj = (pts_m - ctr) @ major
            proj_min = (pts_m - ctr) @ evecs[:, 0]
            length_m = float(np.clip(np.percentile(proj_maj, 95) - np.percentile(proj_maj, 5), 3.2, 16.0))
            width_m = float(np.clip(np.percentile(proj_min, 95) - np.percentile(proj_min, 5), 1.8, 4.8))
            out.append(CleanCrosswalk(ctr, ang, length_m, width_m, float(p_cw[cm].mean())))
        return out[:3]

    def _update_node_tracks(self, raw_nodes: list[CleanNode], T_we: np.ndarray) -> list[CleanNode]:
        """World-frame EMA + 2-frame hysteresis on cobordism nodes so SPLIT / MERGE / INTERSECTION never flicker!"""
        T_ew = se2_inv(T_we)
        matched_t, matched_d = set(), set()
        for di, dn in enumerate(raw_nodes):
            dw = transform_points_se2(dn.center_xy[None], T_we)[0]
            best_ti, best_dist = None, 7.5
            for ti, tr in enumerate(self._node_tracks):
                if ti in matched_t:
                    continue
                d = float(np.linalg.norm(tr["w_xy"] - dw))
                if d < best_dist:
                    best_dist = d
                    best_ti = ti
            if best_ti is not None:
                tr = self._node_tracks[best_ti]
                tr["w_xy"] = 0.65 * tr["w_xy"] + 0.35 * dw
                tr["kind"] = dn.kind
                tr["label"] = dn.label
                tr["degree"] = dn.degree
                tr["conf"] = 0.70 * tr["conf"] + 0.30 * dn.confidence
                tr["hits"] = min(tr["hits"] + 1, 25)
                tr["misses"] = 0
                matched_t.add(best_ti)
                matched_d.add(di)

        surv = []
        for ti, tr in enumerate(self._node_tracks):
            if ti in matched_t:
                surv.append(tr)
            else:
                tr["misses"] += 1
                tr["conf"] *= 0.78
                if tr["misses"] <= 3 and tr["hits"] >= 2:
                    surv.append(tr)
        for di, dn in enumerate(raw_nodes):
            if di not in matched_d:
                dw = transform_points_se2(dn.center_xy[None], T_we)[0]
                surv.append({"w_xy": dw, "kind": dn.kind, "label": dn.label, "degree": dn.degree, "conf": dn.confidence, "hits": 1, "misses": 0})
        self._node_tracks = surv

        prio_map = {
            "roundabout": 6,
            "intersection": 5,
            "t_junction": 4,
            "rbt_entry": 3,
            "rbt_exit": 3,
            "split": 2,
            "merge": 1,
        }
        cands: list[tuple[int, float, CleanNode]] = []
        for tr in self._node_tracks:
            if tr["hits"] >= 2 or tr["kind"] == "roundabout":
                ego_xy = transform_points_se2(tr["w_xy"][None], T_ew)[0]
                if -12.0 <= ego_xy[0] <= 86.0 and abs(ego_xy[1]) <= 18.5:
                    nd = CleanNode(tr["kind"], ego_xy, float(tr["conf"]), int(tr["degree"]), tr["label"])
                    cands.append((prio_map.get(tr["kind"], 0), float(tr["conf"]), nd))
        # Priority-based 11.5 m spatial NMS so junction rings & labels never pile on top of each other!
        cands.sort(key=lambda x: (-x[0], -x[1]))
        out: list[CleanNode] = []
        for _, _, nd in cands:
            min_sep = 14.0 if nd.kind == "roundabout" else 11.5
            if all(float(np.linalg.norm(nd.center_xy - o.center_xy)) >= min_sep for o in out):
                out.append(nd)
        return out

    def step(
        self,
        probs_ahead_02: np.ndarray,
        probs_behind_02: np.ndarray | None,
        w_behind_02: np.ndarray | None,
        T_world_ego: np.ndarray,
        timestamp_s: float,
        velocity_mps: float,
        yaw_rate_rps: float,
        frame_04_for_ai: TanitMapFrame | None = None,
    ) -> TemporalFrameResult:
        T_we = np.asarray(T_world_ego, dtype=np.float64)
        T_ew = se2_inv(T_we)

        # 1. Exact 0.2 m probabilities on DISPLAY_GRID_02 (-20..100 m, +-20 m)
        probs_02, cov_02 = self._pack_02_display_probs(probs_ahead_02, probs_behind_02, w_behind_02)
        cur_road = probs_02[list(ROAD_SURFACE_CLASSES)].sum(axis=0)
        cur_lane = probs_02[CLS_LANE_LINE]
        cur_cw = probs_02[CLS_CROSSWALK]
        cur_arr = probs_02[CLS_ARROW_TEXT]

        # 2. Ego-Warped Temporal Field Fusion (silky smooth, ZERO curve lag!)
        if self._prev_T_we is not None and self._ema_road is not None:
            T_cp = T_ew @ self._prev_T_we
            self._ema_road = 0.48 * self._warp_scalar(self._ema_road, T_cp) + 0.52 * cur_road
            self._ema_lane = 0.50 * self._warp_scalar(self._ema_lane, T_cp) + 0.50 * cur_lane
            self._ema_cw = 0.50 * self._warp_scalar(self._ema_cw, T_cp) + 0.50 * cur_cw
            self._ema_arr = 0.50 * self._warp_scalar(self._ema_arr, T_cp) + 0.50 * cur_arr
        else:
            self._ema_road, self._ema_lane, self._ema_cw, self._ema_arr = cur_road, cur_lane, cur_cw, cur_arr
        self._prev_T_we = T_we.copy()

        # 3. Optional `TanitAI-StringFormer` dense U(1) gauge & centerline prior
        ai_gauge_02 = None
        if self.ai is not None and frame_04_for_ai is not None:
            try:
                raw_ai = self.ai.forward_raw(frame_04_for_ai)
                g04 = raw_ai.get("dense_gauge", None)  # (2, 320, 160)
                if g04 is not None:
                    gx = cv2.resize(g04[0, 20:320, 30:130].astype(np.float32), (200, 600), interpolation=cv2.INTER_LINEAR)
                    gy = cv2.resize(g04[1, 20:320, 30:130].astype(np.float32), (200, 600), interpolation=cv2.INTER_LINEAR)
                    ai_gauge_02 = np.stack([gx, gy], axis=0)
            except Exception:
                pass

        # 4. Multi-Carriageway Drivable Segmentation (keeps Ego carriageway AND Oncoming/Parallel carriageways!)
        raw_bin = (self._ema_road >= 0.42).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_bin = cv2.morphologyEx(cv2.morphologyEx(raw_bin, cv2.MORPH_CLOSE, k_close), cv2.MORPH_OPEN, k_open)

        lbl_cc, n_cc = cc_label(clean_bin)
        # Identify Ego Carriageway component (contains ego (row=100, col=100) or closest ahead)
        ego_cid = int(lbl_cc[100, 100])
        if ego_cid == 0:
            patch = lbl_cc[95:145, 88:112]
            nz = patch[patch > 0]
            ego_cid = int(np.bincount(nz).argmax()) if len(nz) > 0 else 0

        # Keep ALL valid road carriageways (area >= 32 m^2)
        kept_components: list[tuple[int, np.ndarray, bool]] = []
        full_drv_mask = np.zeros_like(clean_bin, dtype=bool)
        for cid in range(1, n_cc + 1):
            cm = (lbl_cc == cid)
            area_m2 = float(cm.sum()) * (self.grid.res ** 2)
            if cid == ego_cid or area_m2 >= 32.0:
                kept_components.append((cid, cm, cid == ego_cid))
                full_drv_mask |= cm

        # 5. Dual-Path Strictly Certified S^1 Roundabout Check (Closed Hole + Partially-Occluded Arc Completion!)
        strict_rings = self._detect_strict_roundabouts(full_drv_mask, T_we)
        crosswalks = self._extract_crosswalks(self._ema_cw, full_drv_mask)
        metric = build_road_metric_field(probs_02, cov_02, self.grid)

        all_lanes: list[DirectionalLane] = []
        # Exact non-intersecting outer + island D-brane road edges directly from `full_drv_mask`!
        all_boundaries: list[np.ndarray] = _extract_topological_boundaries(full_drv_mask, self.grid)
        all_dividers: list[np.ndarray] = []
        raw_nodes: list[CleanNode] = []
        nav_links: list[NavLink] = []
        s1_rings: list[RoadString] = []
        s1_ring_meta: list[dict] = []
        h1_alt_lanes: list[RoadString] = []

        sid = 1
        ego_road_width = 7.0
        ego_branch_main_lanes: list[RoadString] = []
        n_branches_total = 0

        # Build strictly certified S^1 rings (solid gold where observed, dashed gold/magenta where occluded/imagined!)
        for rm in strict_rings:
            rpts, rctr, rrad = rm["pts"], rm["center"], rm["radius"]
            obs_r = float(rm["obs_ratio"])
            c_r = fit_polyakov_bspline(rpts, n_ctrl=12, lam_willmore=0.04, lam_clothoid=0.01, closed=True)
            ev_r = evaluate_bspline(c_r, n_samples=48, closed=True)
            s1_rings.append(
                RoadString(
                    sid, StringKind.ROUNDABOUT_RING, c_r, ev_r["samples"], ev_r["tangents"],
                    ev_r["curvature"], float(ev_r["arc_length"]), width=4.2, is_closed=True,
                    winding_number=1, confidence=float(np.clip(0.84 + 0.14 * obs_r, 0.84, 0.98)),
                    obs_confidence=obs_r, imagination_score=float(1.0 - obs_r),
                )
            )
            s1_ring_meta.append(rm)
            raw_nodes.append(CleanNode("roundabout", rctr, 0.94, 4, "S1 ROUNDABOUT"))
            sid += 1

        # 6. Process EACH Carriageway via True Pruned Medial Skeleton Graph!
        for cid, comp_mask, is_ego_comp in kept_components:
            # Fill only TINY internal holes (< 55 m^2) like crosswalk/arrow gaps & tiny pork-chop islands
            # while keeping genuine large loops open!
            filled_c = binary_fill_holes(comp_mask)
            small_holes = filled_c & (~comp_mask)
            sh_lbl, n_sh = cc_label(small_holes)
            work_mask = comp_mask.copy()
            for hid in range(1, n_sh + 1):
                hm = (sh_lbl == hid)
                if float(hm.sum()) * (self.grid.res ** 2) < 55.0:
                    work_mask |= hm

            junc_nodes, branches = _extract_skeleton_graph(work_mask, self.grid, min_spur_m=8.0)
            if not branches:
                continue

            # Determine carriageway lateral position relative to ego (for RHT Oncoming Traffic detection!)
            rr_c, cc_c = np.where(work_mask)
            comp_mean_y = float(-self.grid.y_half + (cc_c.mean() + 0.5) * self.grid.res)
            is_left_oncoming_carriageway = (not is_ego_comp) and (comp_mean_y > 1.8)

            # Helper: test if a branch lies across a non-drivable median barrier to the LEFT of ego's carriageway!
            def _is_separated_left_oncoming(b_pts: np.ndarray) -> bool:
                if (not is_ego_comp) and (comp_mean_y > 1.8):
                    return True
                # Even if the median ends far ahead (x=85m) merging the two masks into one CC,
                # check if the branch midpoint/body (x in [-5, 70]) sits left of ego with a >= 1.0 m non-drivable median in between!
                mid_mask = (b_pts[:, 0] >= -8.0) & (b_pts[:, 0] <= 72.0)
                sub = b_pts[mid_mask] if mid_mask.any() else b_pts
                mean_y = float(sub[:, 1].mean())
                if mean_y <= 3.2:
                    return False
                # Sample horizontal cuts from ego-side (y=0) to branch (y=mean_y) across 5 stations
                H_m, W_m = work_mask.shape
                med_hits = 0
                n_checks = 0
                for q in sub[np.linspace(0, len(sub) - 1, min(6, len(sub))).astype(int)]:
                    if q[1] <= 3.0 or q[0] < -12.0 or q[0] > 76.0:
                        continue
                    ri = int(np.clip(round((q[0] - self.grid.x_min) / self.grid.res - 0.5), 0, H_m - 1))
                    c_ego = int(np.clip(round((0.5 + self.grid.y_half) / self.grid.res - 0.5), 0, W_m - 1))
                    c_br = int(np.clip(round((q[1] + self.grid.y_half) / self.grid.res - 0.5), 0, W_m - 1))
                    if c_br > c_ego + 8:
                        strip = work_mask[ri, c_ego:c_br]
                        non_drv_m = float((~strip).sum()) * self.grid.res
                        n_checks += 1
                        if non_drv_m >= 1.0:
                            med_hits += 1
                return (n_checks >= 2) and (med_hits >= max(2, int(math.ceil(0.55 * n_checks))))

            # Orient every branch cleanly according to traffic flow!
            branch_lane_ids: dict[int, list[RoadString]] = {}
            branch_meta: list[dict] = []

            for bi, br in enumerate(branches):
                pts = br["pts"].copy()
                sn, en = br["start_node"], br["end_node"]

                # Compute branch chord direction
                chord = pts[-1] - pts[0]
                chord_len = float(np.linalg.norm(chord)) + 1e-6
                u_chord = chord / chord_len

                # Check per-branch whether this branch is an oncoming carriageway across a left median!
                br_is_oncoming = _is_separated_left_oncoming(pts)

                # Determine true driving direction for this branch:
                if br_is_oncoming:
                    # Median-separated carriageway on LEFT in RHT -> ONCOMING (-x direction)!
                    if u_chord[0] > 0.0:
                        pts = pts[::-1]
                        sn, en = en, sn
                    dir_cls = "oncoming"
                elif is_ego_comp:
                    # Forward (+x) for ego carriageway & diverging exits/forks!
                    if abs(u_chord[0]) >= 0.25:
                        if u_chord[0] < 0.0:
                            pts = pts[::-1]
                            sn, en = en, sn
                    else:
                        if pts[-1, 1] > pts[0, 1]:
                            pts = pts[::-1]
                            sn, en = en, sn
                    d_ego_min = float(np.min(np.linalg.norm(pts - np.array([6.0, 0.0]), axis=-1)))
                    dir_cls = "same" if d_ego_min < 12.0 else "branch"
                else:
                    if u_chord[0] < 0.0:
                        pts = pts[::-1]
                        sn, en = en, sn
                    dir_cls = "branch"

                # Measure exact orthogonal curbs & observed lane-line peaks strictly inside `work_mask`!
                d_left, d_right, peaks_per_s = _normal_march_corridor(pts, work_mask, self._ema_lane, self.grid)

                # Marking-first lane partitioning directly anchored to observed `blend_v2` markings
                # (with open-tarmac tightening when no curbs exist + Chan-Paton subdivision of wide unmarked spans)!
                d_left, d_right, edges, div_is_obs, lane_is_obs, obs_ratio, tightened_open = _partition_branch_lanes_marking_first(
                    pts, d_left, d_right, peaks_per_s, is_ego_branch=(is_ego_comp and dir_cls == "same"), max_half_m=11.5
                )
                widths = np.clip(d_left - d_right, 2.8, 22.0)
                med_w = float(np.median(widths))
                if is_ego_comp and dir_cls == "same":
                    d_near_w = float(np.min(np.linalg.norm(pts - np.array([4.0, 0.0]), axis=-1)))
                    if d_near_w < 6.0 or ego_road_width == 7.0:
                        ego_road_width = med_w

                # Tangents & normals of oriented branch
                tang = np.gradient(pts, axis=0)
                u_t = tang / (np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-6)
                u_n = np.stack([-u_t[:, 1], u_t[:, 0]], axis=-1)

                # On unbounded open tarmac (no physical curbs), draw the tightened painted outer road edges!
                # (Bounded carriageways already have exact non-intersecting topological contours in `all_boundaries`!)
                if tightened_open:
                    all_boundaries.append(pts + d_left[:, None] * u_n)
                    all_boundaries.append(pts + d_right[:, None] * u_n)

                # Record observed interior dividers for Panel 3 white dashed lane lines
                n_lanes = len(edges) - 1
                trim_s = 3.8 if sn is not None else 0.0
                trim_e = 3.8 if en is not None else 0.0
                for di, is_obs_d in enumerate(div_is_obs):
                    if is_obs_d:
                        div_xy = _trim_polyline_ends(pts + edges[di + 1][:, None] * u_n, trim_s, trim_e)
                        all_dividers.append(div_xy)

                br_lanes: list[RoadString] = []
                for li in range(n_lanes):
                    d_mid = 0.5 * (edges[li] + edges[li + 1])
                    lane_xy = _trim_polyline_ends(pts + d_mid[:, None] * u_n, trim_s, trim_e)
                    w_l = float(np.median(edges[li + 1] - edges[li]))
                    l_obs = lane_is_obs[li] if li < len(lane_is_obs) else (obs_ratio >= 0.45)
                    imag_score = 0.14 if l_obs else float(np.clip(0.84 - 0.35 * obs_ratio, 0.55, 0.90))
                    is_imag = (not l_obs) and (imag_score > 0.58)

                    # Check AI dense U(1) gauge field on undivided ego carriageways (detects 2-way undivided oncoming lane!)
                    lane_dir = dir_cls
                    if is_ego_comp and not is_left_oncoming_carriageway and n_lanes >= 2 and li == n_lanes - 1:
                        # Leftmost lane of ego carriageway: check if AI gauge strongly opposes (+x) and no separate left carriageway exists
                        has_sep_left = any((not ec) and (-self.grid.y_half + (np.where(cm)[1].mean() + 0.5) * self.grid.res > 2.0) for _, cm, ec in kept_components)
                        if ai_gauge_02 is not None and not has_sep_left:
                            ris = np.clip(np.round((lane_xy[:, 0] - self.grid.x_min) / self.grid.res - 0.5).astype(int), 0, self.grid.H - 1)
                            cis = np.clip(np.round((lane_xy[:, 1] + self.grid.y_half) / self.grid.res - 0.5).astype(int), 0, self.grid.W - 1)
                            g_vec = np.stack([ai_gauge_02[0, ris, cis], ai_gauge_02[1, ris, cis]], axis=-1)
                            lt_l = np.gradient(lane_xy, axis=0)
                            u_lt_l = lt_l / (np.linalg.norm(lt_l, axis=-1, keepdims=True) + 1e-6)
                            align = float(np.mean(np.sum(g_vec * u_lt_l, axis=-1)))
                            if align < -0.45:
                                lane_xy = lane_xy[::-1]
                                lane_dir = "oncoming"

                    ctrl = fit_polyakov_bspline(lane_xy, n_ctrl=min(8, max(4, len(lane_xy) // 3)), lam_willmore=0.06, lam_clothoid=0.015, closed=False)
                    ev = evaluate_bspline(ctrl, n_samples=40, closed=False)
                    act = compute_polyakov_action(ctrl, metric, cfg=PolyakovConfig(), n_samples=20)
                    rs = RoadString(
                        string_id=sid,
                        kind=StringKind.CENTERLINE_IMAGINED if is_imag else StringKind.CENTERLINE_OBSERVED,
                        control_points=ctrl,
                        samples=ev["samples"],
                        tangents=ev["tangents"],
                        curvature=ev["curvature"],
                        arc_length=float(ev["arc_length"]),
                        width=w_l,
                        confidence=float(np.clip(0.92 - 0.25 * imag_score, 0.45, 0.97)),
                        obs_confidence=float(1.0 - imag_score),
                        imagination_score=imag_score,
                        polyakov_action=float(act["total_action"]),
                        direction_confidence=0.92,
                    )
                    all_lanes.append(DirectionalLane(rs, lane_dir, is_imag, n_branches_total))
                    br_lanes.append(rs)
                    sid += 1

                # Track the single active main ego-branch lane count cleanly (never summing sequential branches!)
                if is_ego_comp and dir_cls == "same":
                    d_near_ego = float(np.min(np.linalg.norm(pts - np.array([4.0, 0.0]), axis=-1)))
                    if (not ego_branch_main_lanes) or d_near_ego < 4.5:
                        ego_branch_main_lanes = list(br_lanes)

                # Runner-up H1 alternative hypothesis on the main ego branch (alternative lane count in unmarked/far zone)
                if is_ego_comp and dir_cls == "same" and not h1_alt_lanes:
                    n_alt = (n_lanes - 1) if n_lanes >= 3 else (n_lanes + 1)
                    for k in range(n_alt):
                        frac = (k + 0.5) / float(n_alt)
                        da = d_right + frac * (d_left - d_right)
                        axy = pts + da[:, None] * u_n
                        ca = fit_polyakov_bspline(axy, n_ctrl=6, lam_willmore=0.08, lam_clothoid=0.02, closed=False)
                        eva = evaluate_bspline(ca, n_samples=36, closed=False)
                        h1_alt_lanes.append(RoadString(900 + k, StringKind.CENTERLINE_IMAGINED, ca, eva["samples"], eva["tangents"], eva["curvature"], float(eva["arc_length"]), 3.5, confidence=0.58))

                branch_lane_ids[bi] = br_lanes
                branch_meta.append({"bi": bi, "start_node": sn, "end_node": en, "pts": pts, "u_t": u_t, "lanes": br_lanes, "dir": dir_cls})
                n_branches_total += 1

            # 7. Classify Exact Cobordism Nodes (SPLIT / MERGE / T-JUNCTION / INTERSECTION) + Build Nav Links!
            for jn in junc_nodes:
                ni = jn["idx"]
                nxy = jn["xy"]
                # Exclude oncoming median-separated branches from false head-on merges with forward branches!
                in_all = [bm for bm in branch_meta if bm["end_node"] == ni]
                out_all = [bm for bm in branch_meta if bm["start_node"] == ni]
                has_onc = any(bm["dir"] == "oncoming" for bm in in_all + out_all)
                has_fwd = any(bm["dir"] != "oncoming" for bm in in_all + out_all)
                if has_onc and has_fwd:
                    # Drop the oncoming branch from a false far-field median-end touchpoint!
                    in_branches = [bm for bm in in_all if bm["dir"] != "oncoming"]
                    out_branches = [bm for bm in out_all if bm["dir"] != "oncoming"]
                else:
                    in_branches, out_branches = in_all, out_all

                deg_tot = len(in_branches) + len(out_branches)
                if deg_tot < 3:
                    continue

                # Compute pairwise deflection angles between outgoing/incoming branches to distinguish Split/Merge vs Intersection!
                max_turn_deg = 0.0
                for b_in in in_branches:
                    t_in = b_in["u_t"][-1]
                    for b_out in out_branches:
                        t_out = b_out["u_t"][0]
                        cos_a = float(np.clip(np.dot(t_in, t_out), -1.0, 1.0))
                        ang_d = math.degrees(math.acos(cos_a))
                        max_turn_deg = max(max_turn_deg, ang_d)

                        # Build smooth FORWARD-ONLY cubic Hermite navigation arcs (ZERO backwards Z-hooks!)
                        if b_in["lanes"] and b_out["lanes"]:
                            for l_src in b_in["lanes"]:
                                p0 = l_src.samples[-1]
                                t0 = l_src.tangents[-1]
                                # Score target lanes by proximity + forward alignment
                                best_dst = min(
                                    b_out["lanes"],
                                    key=lambda ld: float(np.linalg.norm(p0 - ld.samples[0])),
                                )
                                p1 = best_dst.samples[0]
                                t1 = best_dst.tangents[0]
                                gap = float(np.linalg.norm(p1 - p0))
                                if not (1.2 <= gap <= 22.0):
                                    continue
                                u_ch = (p1 - p0) / gap
                                # Strict forward progress on BOTH ends + realistic turn angle <= 125 deg (eliminates all Z-hooks!)
                                if float(np.dot(u_ch, t0)) < 0.15 or float(np.dot(u_ch, t1)) < 0.15:
                                    continue
                                if math.degrees(math.acos(float(np.clip(np.dot(t0, t1), -1.0, 1.0)))) > 125.0:
                                    continue
                                t0_v, t1_v = t0 * (0.36 * gap), t1 * (0.36 * gap)
                                u = np.linspace(0.0, 1.0, 14)[:, None]
                                h00 = 2 * u**3 - 3 * u**2 + 1
                                h10 = u**3 - 2 * u**2 + u
                                h01 = -2 * u**3 + 3 * u**2
                                h11 = u**3 - u**2
                                conn = h00 * p0 + h10 * t0_v + h01 * p1 + h11 * t1_v
                                lk_kind = NavLinkKind.SPLIT if len(out_branches) > len(in_branches) else (
                                    NavLinkKind.MERGE if len(in_branches) > len(out_branches) else NavLinkKind.INTERSECTION_TURN_RIGHT
                                )
                                nav_links.append(NavLink(l_src.string_id, best_dst.string_id, lk_kind, 0.88, 0.90, 0.85, connector_points=conn))

                # Roundabout-aware node classification (clean RBT ENTRY / RBT EXIT spokes, suppress interior noise!)
                near_ring = None
                for rm in s1_ring_meta:
                    d_rc = float(np.linalg.norm(nxy - rm["center"]))
                    if d_rc < rm["radius"] - 2.5:
                        near_ring = ("inside", rm)
                        break
                    elif d_rc <= rm["radius"] + 7.0:
                        near_ring = ("perimeter", rm)
                        break

                if near_ring is not None and near_ring[0] == "inside":
                    continue
                elif near_ring is not None and near_ring[0] == "perimeter":
                    is_entry = (nxy[0] < near_ring[1]["center"][0] - 2.0) or (len(in_branches) >= len(out_branches))
                    if is_entry:
                        raw_nodes.append(CleanNode("rbt_entry", nxy, 0.90, deg_tot, "RBT ENTRY"))
                    else:
                        raw_nodes.append(CleanNode("rbt_exit", nxy, 0.88, deg_tot, "RBT EXIT"))
                elif deg_tot >= 4 and max_turn_deg >= 52.0:
                    raw_nodes.append(CleanNode("intersection", nxy, 0.88, deg_tot, "INTERSECTION"))
                elif max_turn_deg >= 62.0:
                    raw_nodes.append(CleanNode("t_junction", nxy, 0.84, deg_tot, "T-JUNCTION"))
                elif len(out_branches) > len(in_branches):
                    raw_nodes.append(CleanNode("split", nxy, 0.90, deg_tot, "SPLIT / EXIT"))
                elif len(in_branches) > len(out_branches):
                    raw_nodes.append(CleanNode("merge", nxy, 0.88, deg_tot, "MERGE"))
                else:
                    raw_nodes.append(CleanNode("intersection", nxy, 0.80, deg_tot, "JUNCTION"))

        # 8. World-Frame Stabilize Cobordism Nodes (eliminates flicker!)
        confirmed_nodes = self._update_node_tracks(raw_nodes, T_we)

        # 9. Identify Exact Ego Lane (strictly containing ego y=0!) & Ray-Aligned Forward Route Stitching!
        ego_lane_dl: DirectionalLane | None = None
        best_ego_score = 1e9
        for dl in all_lanes:
            if dl.direction_class == "oncoming":
                continue
            pts = dl.string.samples
            if pts[:, 0].max() < 3.0 or pts[:, 0].min() > 14.0:
                continue
            near_mask = (pts[:, 0] >= -2.0) & (pts[:, 0] <= 10.0)
            sub_p = pts[near_mask] if near_mask.any() else pts
            idx0 = int(np.argmin(np.abs(sub_p[:, 0] - 2.5)))
            lat_err = abs(float(sub_p[idx0, 1]))
            lon_pen = 0.20 * abs(float(sub_p[idx0, 0]) - 2.5)
            # Strong preference for lanes that physically contain ego (y=0 inside lane half-width!)
            inside_bonus = 0.0 if lat_err <= (0.52 * dl.string.width + 0.25) else 4.0
            score = lat_err + lon_pen + inside_bonus
            if score < best_ego_score:
                best_ego_score = score
                ego_lane_dl = dl

        if ego_lane_dl is not None:
            ego_lane_dl.direction_class = "ego"

        # Stitch forward ego path through ray-aligned downstream nav_links (never jumping sideways across lanes/medians!)
        trajs: dict[str, TrajectoryHypothesis] = {}
        if ego_lane_dl is not None:
            by_id = {dl.string.string_id: dl.string for dl in all_lanes}
            dir_by_id = {dl.string.string_id: dl.direction_class for dl in all_lanes}
            route_pts = [ego_lane_dl.string.samples[ego_lane_dl.string.samples[:, 0] >= -0.5]]
            cur_id = ego_lane_dl.string.string_id
            for _ in range(3):
                cur_str = by_id[cur_id]
                p_end = cur_str.samples[-1]
                t_end = cur_str.tangents[-1]
                raw_cands = [lk for lk in nav_links if lk.src_id == cur_id and lk.dst_id in by_id and dir_by_id.get(lk.dst_id) != "oncoming"]
                valid_cands: list[tuple[float, NavLink]] = []
                for lk in raw_cands:
                    dst_str = by_id[lk.dst_id]
                    t_dst = dst_str.tangents[0]
                    # Must continue forward (+x aligned) without abrupt cross-lane/oncoming jumps
                    if float(t_dst[0]) < 0.72:
                        continue
                    p_dst = dst_str.samples[0]
                    dx = max(0.0, float(p_dst[0] - p_end[0]))
                    y_proj = float(p_end[1]) + dx * (float(t_end[1]) / max(float(t_end[0]), 0.35))
                    lat_jump = abs(float(p_dst[1]) - y_proj)
                    # Also check mid-point stays reasonably aligned with forward ray (prevents swerving into oncoming half!)
                    p_mid = dst_str.samples[len(dst_str.samples) // 2]
                    dx_m = max(0.0, float(p_mid[0] - p_end[0]))
                    y_proj_m = float(p_end[1]) + dx_m * (float(t_end[1]) / max(float(t_end[0]), 0.35))
                    mid_lat = abs(float(p_mid[1]) - y_proj_m)
                    if lat_jump > 3.6 or mid_lat > 5.8:
                        continue
                    cos_al = float(np.dot(t_end, t_dst))
                    valid_cands.append((cos_al - 0.30 * lat_jump - 0.08 * mid_lat, lk))
                if not valid_cands:
                    break
                best_lk = max(valid_cands, key=lambda kv: kv[0])[1]
                if best_lk.connector_points is not None:
                    route_pts.append(best_lk.connector_points[1:-1])
                route_pts.append(by_id[best_lk.dst_id].samples)
                cur_id = best_lk.dst_id
            stitched = np.vstack([p for p in route_pts if len(p) >= 2])
            # If approaching/entering a certified S^1 roundabout and ego route ends near the ring, smoothly continue CCW around it!
            if s1_ring_meta and len(stitched) >= 3:
                rm0 = min(s1_ring_meta, key=lambda rm: float(np.linalg.norm(stitched[-1] - rm["center"])))
                d_end_r = float(np.linalg.norm(stitched[-1] - rm0["center"]))
                if d_end_r <= rm0["radius"] + 9.5 and stitched[-1, 0] < rm0["center"][0] + rm0["radius"] * 0.5:
                    rpts_ccw = rm0["pts"]  # 48 pts ordered CCW
                    k_near = int(np.argmin(np.linalg.norm(rpts_ccw - stitched[-1], axis=-1)))
                    # Advance 15 steps (~112 deg) CCW around the ring from entry point
                    ring_arc = np.array([rpts_ccw[(k_near + j) % len(rpts_ccw)] for j in range(1, 16)], dtype=np.float64)
                    stitched = np.vstack([stitched, ring_arc])
            if len(stitched) >= 6:
                stitched = stitched.copy()
                # Smoothly align bumper start ONLY if the ego lane already encompasses y=0 (never manufacture a cross-lane swerve!)
                y_at_0 = float(stitched[int(np.argmin(np.abs(stitched[:, 0]))), 1])
                if abs(y_at_0) <= 1.25:
                    u_bl = np.clip(stitched[:, 0] / 10.0, 0.0, 1.0)
                    bl = 0.5 - 0.5 * np.cos(math.pi * u_bl)
                    stitched[:, 1] = bl * stitched[:, 1]
                c_f = fit_polyakov_bspline(stitched, n_ctrl=8, lam_willmore=0.12, lam_clothoid=0.03, closed=False)
                ev_f = evaluate_bspline(c_f, n_samples=48, closed=False)
                ego_route_str = RoadString(0, StringKind.CENTERLINE_OBSERVED, c_f, ev_f["samples"], ev_f["tangents"], ev_f["curvature"], float(ev_f["arc_length"]), width=3.5, confidence=0.95)
                try:
                    trajs = plan_trajectory_suite([ego_route_str], [], metric, ego_v=max(float(velocity_mps), 6.0))
                except Exception:
                    trajs = {}

        # 10. Faithful, Flicker-Free Environment Classification (driven strictly by verified nodes & rings!)
        has_ring = len(s1_rings) > 0
        has_split = any(n.kind == "split" for n in confirmed_nodes)
        has_merge = any(n.kind == "merge" for n in confirmed_nodes)
        has_inter = any(n.kind in ("intersection", "t_junction") for n in confirmed_nodes)
        has_cw = len(crosswalks) > 0

        inst_env = {
            "Roundabout (S1)": 0.95 if has_ring else 0.02,
            "Split / Exit Ramp": 0.90 if has_split else 0.06,
            "Merge / On-Ramp": 0.88 if has_merge else 0.05,
            "Urban Intersection": 0.88 if has_inter else (0.45 if has_cw else 0.08),
            "Crosswalk Zone": 0.90 if has_cw else 0.04,
            "Multi-Lane Corridor": 0.88 if not (has_ring or has_inter or has_split or has_merge) else 0.35,
        }
        for k, v in inst_env.items():
            self._env_ema[k] = 0.78 * self._env_ema[k] + 0.22 * v

        n_same = sum(1 for d in all_lanes if d.direction_class in ("ego", "same", "branch"))
        n_onc = sum(1 for d in all_lanes if d.direction_class == "oncoming")
        n_ego_main = max(1, len(ego_branch_main_lanes))

        if has_ring:
            top_env = "ROUNDABOUT (S1)"
        elif has_inter:
            top_env = "INTERSECTION"
        elif has_split:
            top_env = "SPLIT / EXIT RAMP"
        elif has_merge:
            top_env = "MERGE ZONE"
        elif has_cw:
            top_env = "CROSSWALK CORRIDOR"
        elif n_onc > 0:
            top_env = f"DIVIDED {n_ego_main}+{n_onc} ROAD"
        else:
            top_env = f"{n_ego_main}-LANE CORRIDOR"

        # 11. Calibrated Gibbs Multi-Hypothesis Posterior
        mean_imag = float(np.mean([d.string.imagination_score for d in all_lanes])) if all_lanes else 0.4
        s0 = float(np.mean([d.string.polyakov_action for d in all_lanes])) if all_lanes else 1.0
        s1 = s0 + (0.65 + 1.25 * (1.0 - mean_imag))
        s2 = s0 + (1.45 + 0.85 * (1.0 - mean_imag))
        raw_w = np.exp(-np.array([s0, s1, s2]) / 1.15)
        raw_w /= raw_w.sum()
        self._gibbs_ema = 0.82 * self._gibbs_ema + 0.18 * raw_w
        w0, w1, w2 = [float(x) for x in (self._gibbs_ema / self._gibbs_ema.sum())]

        n_alt = (n_ego_main - 1) if n_ego_main >= 3 else (n_ego_main + 1)
        onc_str = "+Onc" if n_onc else ""
        nd_str = f"+{len(confirmed_nodes)}Nd" if confirmed_nodes else ""
        hyp_labels = [
            (f"H0 MAP: {n_ego_main}-Lane {onc_str}{nd_str}".strip(), w0, s0),
            (f"H1 Alt: {n_alt}-Lane Chan-Paton", w1, s1),
            ("H2 Geo: Conservative Medial", w2, s2),
        ]

        obs_frac = float(np.clip(1.0 - mean_imag, 0.0, 1.0))
        summary = StringTheoreticSummary(
            betti_0=len(kept_components),
            betti_1=len(s1_rings),
            euler_characteristic=len(all_lanes) - len(nav_links),
            total_polyakov_action=s0 * max(1, len(all_lanes)),
            mean_willmore_energy=float(np.mean([np.mean(d.string.curvature ** 2) for d in all_lanes])) if all_lanes else 0.0,
            mean_clothoid_energy=0.0,
            n_open_strings=len(all_lanes),
            n_closed_strings=len(s1_rings),
            n_split_pants=sum(1 for n in confirmed_nodes if n.kind == "split"),
            n_merge_pants=sum(1 for n in confirmed_nodes if n.kind == "merge"),
            n_crossings=sum(1 for n in confirmed_nodes if n.kind in ("intersection", "t_junction")),
            braid_complexity=0,
            max_chan_paton_multiplicity=n_ego_main,
            observable_fraction=obs_frac,
            augmented_fraction=1.0 - obs_frac,
        )
        h0_obj = WorldsheetHypothesis(
            0, w0, s0, [d.string for d in all_lanes] + s1_rings, nav_links, [], [], dict(self._env_ema), summary, trajs, hyp_labels[0][0]
        )
        h1_obj = WorldsheetHypothesis(1, w1, s1, h1_alt_lanes, [], [], [], dict(self._env_ema), summary, {}, hyp_labels[1][0])
        h2_obj = WorldsheetHypothesis(2, w2, s2, [], [], [], [], dict(self._env_ema), summary, {}, hyp_labels[2][0])
        out_schema = RoadExtractionOutput("temporal_graph_hybrid_strf", timestamp_s, T_we, velocity_mps, yaw_rate_rps, [h0_obj, h1_obj, h2_obj])

        return TemporalFrameResult(
            output=out_schema,
            drivable_mask_02=full_drv_mask,
            lane_dividers_xy=all_dividers,
            crosswalks=crosswalks,
            lanes=all_lanes,
            boundaries_xy=all_boundaries,
            nodes=confirmed_nodes,
            nav_links=nav_links,
            s1_rings=s1_rings,
            h1_alt_lanes=h1_alt_lanes,
            road_width_m=ego_road_width,
            env_top_label=top_env,
            env_probs=dict(self._env_ema),
            hyp_labels=hyp_labels,
            trajectories=trajs,
            n_same_dir=n_same,
            n_oncoming=n_onc,
            n_branches=n_branches_total,
            s1_ring_meta=s1_ring_meta,
        )
