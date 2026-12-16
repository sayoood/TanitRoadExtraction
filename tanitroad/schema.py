"""Unified typed schemas for TanitRoadExtraction (TanitString).

Every paradigm — Algorithmic (TanitAlgo-STRF), AI-Driven (TanitAI-StringFormer), and Hybrid
(TanitHybrid-STRF) — emits the exact same structured `RoadExtractionOutput` contract so that
evaluations, visualizations, trajectory planners, and downstream stacks compare them identically.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class StringKind(str, Enum):
    CENTERLINE_OBSERVED = "centerline_observed"
    CENTERLINE_IMAGINED = "centerline_imagined"      # Unmarked / occluded lane hypothesis
    BOUNDARY_LEFT = "boundary_left"                  # Left D-brane road edge
    BOUNDARY_RIGHT = "boundary_right"                # Right D-brane road edge
    LANE_DIVIDER = "lane_divider"
    ROUNDABOUT_RING = "roundabout_ring"              # Closed string S^1
    CONNECTOR_VIRTUAL = "connector_virtual"          # Intersection / merge / split connector
    CROSSWALK = "crosswalk"
    STOP_LINE = "stop_line"


class InteractionVertexKind(str, Enum):
    CYLINDER = "cylinder"                            # 1 -> 1 continuing corridor
    SPLIT_PANTS = "split_pants"                      # 1 -> 2 divergence / ramp exit
    MERGE_PANTS = "merge_pants"                      # 2 -> 1 convergence / zipper merge
    T_INTERSECTION = "t_intersection"                # 3-way crossing
    FOUR_WAY_INTERSECTION = "four_way_intersection"  # 4-way crossing
    Y_JUNCTION = "y_junction"                        # Acute Y fork / merge
    MULTI_WAY_INTERSECTION = "multi_way_intersection"
    ROUNDABOUT_COUPLING = "roundabout_coupling"      # Open string coupled to closed S^1 ring
    ROUNDABOUT_RING = "roundabout_ring"              # Closed S^1 circulatory hub


class ArrowKind(str, Enum):
    STRAIGHT = "straight"
    LEFT = "left"
    RIGHT = "right"
    STRAIGHT_LEFT = "straight_left"
    STRAIGHT_RIGHT = "straight_right"
    LEFT_RIGHT = "left_right"
    U_TURN = "u_turn"
    MERGE_LEFT = "merge_left"
    MERGE_RIGHT = "merge_right"


class EnvironmentKind(str, Enum):
    STRAIGHT_CORRIDOR = "straight_corridor"
    CURVED_CORRIDOR = "curved_corridor"
    MULTI_LANE_HIGHWAY = "multi_lane_highway"
    MERGE_ZONE = "merge_zone"
    SPLIT_ZONE = "split_zone"
    T_INTERSECTION = "t_intersection"
    FOUR_WAY_INTERSECTION = "four_way_intersection"
    Y_JUNCTION = "y_junction"
    ROUNDABOUT = "roundabout"
    UNMARKED_ROAD = "unmarked_road"
    CROSSWALK_ZONE = "crosswalk_zone"
    COMPLEX_URBAN = "complex_urban"


class NavLinkKind(str, Enum):
    SUCCESSOR = "successor"
    MERGE = "merge"
    SPLIT = "split"
    LEFT_CHANGE = "left_change"
    RIGHT_CHANGE = "right_change"
    INTERSECTION_TURN_LEFT = "intersection_turn_left"
    INTERSECTION_TURN_RIGHT = "intersection_turn_right"
    INTERSECTION_STRAIGHT = "intersection_straight"
    ROUNDABOUT_ENTER = "roundabout_enter"
    ROUNDABOUT_CIRCULATE = "roundabout_circulate"
    ROUNDABOUT_EXIT = "roundabout_exit"


@dataclass
class RoadString:
    """A single smooth road/lane geometric string parameterized by a clamped cubic B-spline."""
    string_id: int
    kind: StringKind
    control_points: np.ndarray            # (M, 2) B-spline control points in ego BEV metres (x fwd, y left)
    samples: np.ndarray                   # (N, 2) densely evaluated spline points (x, y)
    tangents: np.ndarray                  # (N, 2) unit tangent vectors along driving direction
    curvature: np.ndarray                 # (N,) signed curvature kappa(s) [1/m]
    arc_length: float                     # Total length [m]
    width: float = 3.5                    # Estimated lane width [m]
    is_closed: bool = False               # True for closed S^1 roundabout rings
    winding_number: int = 0               # +1 CCW, -1 CW for closed strings
    # Decomposed confidence & observability
    confidence: float = 1.0               # Overall calibrated confidence in [0, 1]
    obs_confidence: float = 1.0           # Direct observation support (from TanitMap cov + marking score)
    imagination_score: float = 0.0        # Fraction of string inferred/augmented without direct markings [0, 1]
    polyakov_action: float = 0.0          # Generalized Polyakov-Willmore action S[gamma]
    chan_paton_index: int = 0             # Lane index across D-brane carriageway bundle (0 = rightmost)
    chan_paton_multiplicity: int = 1      # Total parallel lanes N in bundle
    left_boundary_id: int | None = None
    right_boundary_id: int | None = None
    direction_confidence: float = 1.0     # Confidence of Z2/U(1) driving direction gauge
    speed_limit_mps: float = 13.9         # Estimated navigable speed [m/s]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavLink:
    """Directed topological navigation link between two lane strings."""
    src_id: int
    dst_id: int
    kind: NavLinkKind
    confidence: float                     # Calibrated link probability [0, 1]
    geom_compatibility: float             # Endpoint & tangent C^1/G^1 continuity score [0, 1]
    semantic_compatibility: float         # Neural / rule semantic score [0, 1]
    braid_crossing: int = 0               # Artin braid generator sign (+1 over, -1 under, 0 planar)
    turning_angle_rad: float = 0.0
    connector_points: np.ndarray | None = None  # Optional smooth virtual connector curve (K, 2)


@dataclass
class InteractionVertex:
    """String-theoretic topological vertex (cobordism primitive) in the road manifold."""
    vertex_id: int
    kind: InteractionVertexKind
    center: np.ndarray                    # (2,) world/ego (x, y) position
    radius: float                         # Effective interaction zone radius [m]
    incident_string_ids: list[int]
    in_degree: int
    out_degree: int
    confidence: float
    euler_contribution: int = 0           # Contribution to Euler characteristic / genus
    roundabout_inner_radius: float | None = None
    roundabout_outer_radius: float | None = None
    winding_number: int = 0


@dataclass
class RoadArrow:
    """Detected or inferred road arrow / driving direction glyph."""
    arrow_id: int
    kind: ArrowKind
    position: np.ndarray                  # (2,) (x, y)
    direction: np.ndarray                 # (2,) unit vector
    confidence: float
    linked_string_id: int | None = None
    is_augmented: bool = False            # True if inferred from topology/ego-flow rather than visible paint


@dataclass
class StringTheoreticSummary:
    """Global topological and differential-geometric invariants of the extracted road worldsheet."""
    betti_0: int                          # Connected road components
    betti_1: int                          # Independent cycles (>=1 certifies roundabout/loop)
    euler_characteristic: int             # chi = V - E
    total_polyakov_action: float          # Sum of worldsheet string actions
    mean_willmore_energy: float           # Mean integral(kappa^2 ds)
    mean_clothoid_energy: float           # Mean integral((dkappa/ds)^2 ds)
    n_open_strings: int
    n_closed_strings: int
    n_split_pants: int                    # Y_{1->2} vertices
    n_merge_pants: int                    # Y_{2->1} vertices
    n_crossings: int                      # 3/4/multi-way scattering vertices
    braid_complexity: int                 # Number of non-trivial Artin braid lane-weave crossings
    max_chan_paton_multiplicity: int      # Max parallel lanes in a carriageway tube
    observable_fraction: float            # Share of extracted geometry directly observed
    augmented_fraction: float             # Share of extracted geometry imagined/augmented


@dataclass
class TrajectoryHypothesis:
    """Physically-grounded optimal trajectory hypothesis on the extracted smooth road manifold."""
    mode: str                             # comfort | racing | drift | safety | eco
    points: np.ndarray                    # (T, 2) (x, y) positions [m]
    headings: np.ndarray                  # (T,) vehicle heading psi [rad] (note: differs from path tangent in drift!)
    path_tangents: np.ndarray             # (T,) velocity course angle chi [rad]
    slip_angles: np.ndarray               # (T,) sideslip angle beta = psi - chi [rad]
    velocities: np.ndarray                # (T,) speed profile v(t) [m/s]
    curvatures: np.ndarray                # (T,) path curvature kappa [1/m]
    steering_angles: np.ndarray           # (T,) front wheel steer delta [rad]
    lat_accel: np.ndarray                 # (T,) lateral acceleration [m/s^2]
    lon_accel: np.ndarray                 # (T,) longitudinal acceleration [m/s^2]
    jerk: np.ndarray                      # (T,) scalar jerk magnitude [m/s^3]
    timestamps: np.ndarray                # (T,) time [s]
    target_string_ids: list[int]          # Sequence of navigated lane strings
    feasibility_score: float              # [0, 1] inside D-brane free-space + tire friction envelope
    objective_value: float                # Mode-specific cost
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class WorldsheetHypothesis:
    """One ranked joint (Geometry + Topology) hypothesis in the String Path Integral."""
    hypothesis_id: int
    posterior_weight: float               # Normalized Gibbs weight w_k = exp(-S_k/T) / Z
    worldsheet_action: float              # Total action S_k
    strings: list[RoadString]
    nav_links: list[NavLink]
    vertices: list[InteractionVertex]
    arrows: list[RoadArrow]
    environments: dict[str, float]        # EnvironmentKind.value -> calibrated probability
    strf_summary: StringTheoreticSummary
    trajectories: dict[str, TrajectoryHypothesis] = field(default_factory=dict)
    description: str = ""


@dataclass
class RoadExtractionOutput:
    """Complete multi-hypothesis road extraction output for one timestamp."""
    method: str                           # algo_strf | ai_stringformer | hybrid_strf
    timestamp_s: float
    ego_pose_se2: np.ndarray              # (3, 3) SE(2) world <- ego
    ego_velocity_mps: float
    ego_yaw_rate_rps: float
    hypotheses: list[WorldsheetHypothesis]  # Sorted descending by posterior_weight (index 0 = MAP)
    # Optional dense auxiliary fields on the BEV grid (H, W) for rich visualization & hybrid fusion
    dense_gauge_field: np.ndarray | None = None        # (2, H, W) unit driving-direction vector field A(x, y)
    dense_imagination_mask: np.ndarray | None = None   # (H, W) probability cell is augmented/imagined
    dense_epistemic_unc: np.ndarray | None = None      # (H, W) epistemic uncertainty map
    dense_drivable_completed: np.ndarray | None = None # (H, W) occluded-completed drivable probability
    dense_centerline_field: np.ndarray | None = None   # (H, W) centerline ridge affinity
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def map_hypothesis(self) -> WorldsheetHypothesis:
        return self.hypotheses[0]


def to_serializable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, and numpy arrays to JSON-safe Python primitives."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return np.round(obj.astype(np.float64), 4).tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_serializable(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj
