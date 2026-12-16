"""System B: TanitAI-StringFormer — Frontier AI-Driven String-Theoretic Road Topology & Geometry Network.

Strict inference input: ONLY TanitMapping `blend_v2` BEV maps + ego motion (16, 320, 160). Zero camera pixels!

Architecture highlights:
  1. Multi-scale ConvNeXt-FPN BEV Encoder (1/2, 1/4, 1/8, 1/16) with 7x7 depthwise receptive fields
  2. Global Masked-Imagination Transformer Bottleneck (4 pre-norm MHSA layers over 20x10 BEV tokens)
     completing occluded shadows & unmarked stretches
  3. Multi-Task Dense String-Field Head at 1/4 resolution (80x40):
       drivable_completed, centerline_ridge, left/right D-brane boundary, U(1) gauge direction field,
       7-class cobordism vertex heatmaps, heteroscedastic epistemic uncertainty
  4. Hierarchical Parametric B-Spline String-Query Transformer Decoder (3 iterative-refinement layers,
     40 string queries + 12 arrow queries) with K=3 multi-hypothesis mixture outputs
  5. TopoLogic Geometric + Semantic Bilinear Connectivity Head (longitudinal & lateral lane links)
     explicitly fusing differentiable endpoint-distance & tangent compatibility with query embeddings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StringFormerConfig:
    in_ch: int = 16
    dims: tuple[int, int, int, int] = (48, 96, 192, 256)
    d_model: int = 256
    n_heads: int = 8
    n_bottleneck_layers: int = 4
    n_dec_layers: int = 3
    n_string_queries: int = 40
    n_arrow_queries: int = 12
    n_ctrl: int = 8
    n_string_classes: int = 6       # 0:bg, 1:cl_obs, 2:cl_imag, 3:roundabout_S1, 4:boundary, 5:crosswalk
    n_arrow_classes: int = 10       # 0:bg, 1..9 ArrowKind
    n_env_classes: int = 12
    n_hypotheses: int = 3
    # Paper ablation flags
    use_imagination_bottleneck: bool = True
    use_topologic_geom: bool = True
    use_dense_aux: bool = True


class LayerNorm2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(c))
        self.b = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.w[:, None, None] * x + self.b[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, c: int, k: int = 7, expand: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.norm = LayerNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * expand, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(c * expand, c, 1)
        self.gamma = nn.Parameter(torch.full((c, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return x + self.gamma * h


def build_2d_sincos_pos(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return (1, h*w, dim) 2D sinusoidal positional embeddings."""
    assert dim % 4 == 0
    d_quarter = dim // 4
    omega = torch.exp(torch.arange(d_quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_quarter))
    ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32)
    xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega[None, :] * math.pi * 2.0
    out_x = gx.reshape(-1, 1) * omega[None, :] * math.pi * 2.0
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pos.unsqueeze(0).to(dtype)


class TopoLogicHead(nn.Module):
    """TopoLogic-inspired Geometric + Semantic Lane-to-Lane Connectivity Predictor.

    Combines learned pairwise query interactions with explicit differentiable endpoint distances,
    relative offsets, and tangent cosine alignments computed directly from predicted B-spline
    control points.
    """

    def __init__(self, d_model: int, use_geom: bool = True):
        super().__init__()
        self.use_geom = use_geom
        self.proj_src = nn.Linear(d_model, 128)
        self.proj_dst = nn.Linear(d_model, 128)
        geom_dim = 8 if use_geom else 0
        self.mlp_lon = nn.Sequential(
            nn.Linear(128 * 3 + geom_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.mlp_lat = nn.Sequential(
            nn.Linear(128 * 3 + geom_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, q: torch.Tensor, ctrl_uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q: (B, Q, D), ctrl_uv: (B, Q, M, 2) in [0, 1]^2 -> (adj_lon_logits, adj_lat_logits) (B, Q, Q)."""
        B, Q, _ = q.shape
        qs = self.proj_src(q)  # (B, Q, 128)
        qd = self.proj_dst(q)  # (B, Q, 128)
        si = qs[:, :, None, :].expand(B, Q, Q, -1)
        dj = qd[:, None, :, :].expand(B, Q, Q, -1)
        feats = [si, dj, si * dj]

        if self.use_geom:
            # Convert normalized UV to metric scale (x span 128m, y span 64m) for physically calibrated geometry!
            scale = torch.tensor([128.0, 64.0], device=ctrl_uv.device, dtype=ctrl_uv.dtype)
            pts = ctrl_uv * scale  # (B, Q, M, 2)
            p_end = pts[:, :, -1, :]                           # (B, Q, 2)
            p_start = pts[:, :, 0, :]                          # (B, Q, 2)
            p_mid = pts[:, :, pts.shape[2] // 2, :]            # (B, Q, 2)
            t_end = F.normalize(pts[:, :, -1, :] - pts[:, :, -2, :], dim=-1, eps=1e-4)
            t_start = F.normalize(pts[:, :, 1, :] - pts[:, :, 0, :], dim=-1, eps=1e-4)
            t_mid = F.normalize(pts[:, :, -2, :] - pts[:, :, 1, :], dim=-1, eps=1e-4)

            delta = p_start[:, None, :, :] - p_end[:, :, None, :]          # (B, Q, Q, 2)
            dist = torch.linalg.norm(delta, dim=-1, keepdim=True)          # (B, Q, Q, 1)
            dir_ij = delta / dist.clamp_min(0.5)
            tng_align = (t_end[:, :, None, :] * t_start[:, None, :, :]).sum(-1, keepdim=True)
            fwd_align = (t_end[:, :, None, :] * dir_ij).sum(-1, keepdim=True)
            mid_delta = p_mid[:, None, :, :] - p_mid[:, :, None, :]
            mid_dist = torch.linalg.norm(mid_delta, dim=-1, keepdim=True)
            par_align = (t_mid[:, :, None, :] * t_mid[:, None, :, :]).sum(-1, keepdim=True)
            # Signed lateral offset between midpoints (for left/right lane-change detection!)
            n_mid = torch.stack([-t_mid[..., 1], t_mid[..., 0]], dim=-1)
            lat_off = (mid_delta * n_mid[:, :, None, :]).sum(-1, keepdim=True)

            geom = torch.cat(
                [
                    torch.exp(-dist / 10.0),
                    torch.clamp(dist / 30.0, 0.0, 2.0),
                    tng_align,
                    fwd_align,
                    torch.exp(-((mid_dist - 3.5) ** 2) / 4.0),
                    torch.clamp(mid_dist / 20.0, 0.0, 2.0),
                    par_align,
                    torch.clamp(lat_off / 8.0, -2.0, 2.0),
                ],
                dim=-1,
            )
            feats.append(geom)

        pair = torch.cat(feats, dim=-1)
        lon = self.mlp_lon(pair).squeeze(-1)
        lat = self.mlp_lat(pair).squeeze(-1)
        # Mask out self-loops cleanly
        eye = torch.eye(Q, device=q.device, dtype=torch.bool)[None, :, :]
        lon = lon.masked_fill(eye, -12.0)
        lat = lat.masked_fill(eye, -12.0)
        return lon, lat


class TanitStringFormer(nn.Module):
    """End-to-end AI-Driven String-Theoretic Road Geometry, Topology & Uncertainty Transformer."""

    def __init__(self, cfg: StringFormerConfig = StringFormerConfig()):
        super().__init__()
        self.cfg = cfg
        c1, c2, c3, c4 = cfg.dims
        d = cfg.d_model

        # 1. Multi-Scale ConvNeXt BEV Encoder (320x160 -> 160x80 -> 80x40 -> 40x20 -> 20x10)
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_ch, c1, 3, stride=2, padding=1),
            LayerNorm2d(c1),
            nn.GELU(),
            ConvNeXtBlock(c1, k=5),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            LayerNorm2d(c2),
            ConvNeXtBlock(c2, k=7),
            ConvNeXtBlock(c2, k=7),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, stride=2, padding=1),
            LayerNorm2d(c3),
            ConvNeXtBlock(c3, k=7),
            ConvNeXtBlock(c3, k=7),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(c3, c4, 3, stride=2, padding=1),
            LayerNorm2d(c4),
            ConvNeXtBlock(c4, k=5),
            ConvNeXtBlock(c4, k=5),
        )

        # 2. Global Masked-Imagination Transformer Bottleneck at 1/16 (20x10 = 200 tokens)
        if cfg.use_imagination_bottleneck:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=c4, nhead=cfg.n_heads, dim_feedforward=c4 * 3, dropout=0.05,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.bottleneck = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_bottleneck_layers)
        else:
            self.bottleneck = nn.Identity()

        # 3. FPN Lateral Fusion -> 1/8 (memory) and 1/4 (dense string fields)
        self.lat4 = nn.Conv2d(c4, d, 1)
        self.lat3 = nn.Conv2d(c3, d, 1)
        self.lat2 = nn.Conv2d(c2, 128, 1)
        self.fpn3 = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), LayerNorm2d(d), nn.GELU())
        self.fpn2 = nn.Sequential(
            nn.Conv2d(d + 128, 128, 3, padding=1),
            LayerNorm2d(128),
            nn.GELU(),
            ConvNeXtBlock(128, k=5),
        )

        # 4. Dense Auxiliary String-Field Heads at 1/4 (80x40)
        self.head_drivable = nn.Conv2d(128, 1, 1)
        self.head_centerline = nn.Conv2d(128, 1, 1)
        self.head_boundary = nn.Conv2d(128, 2, 1)
        self.head_gauge = nn.Conv2d(128, 2, 1)
        self.head_vertices = nn.Conv2d(128, 7, 1)
        self.head_epistemic = nn.Conv2d(128, 1, 1)

        # 5. Hierarchical Parametric B-Spline String-Query & Arrow-Query Transformer Decoder
        self.string_queries = nn.Embedding(cfg.n_string_queries, d)
        self.arrow_queries = nn.Embedding(cfg.n_arrow_queries, d)
        self.dec_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=d, nhead=cfg.n_heads, dim_feedforward=d * 3, dropout=0.05,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(cfg.n_dec_layers)
        ])

        # Iterative B-spline control-point refinement heads with Deformable BEV Feature Sampling!
        self.ctrl_init = nn.Linear(d, cfg.n_ctrl * 2)
        self.sample_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(128 * cfg.n_ctrl, d), nn.LayerNorm(d), nn.GELU())
            for _ in range(cfg.n_dec_layers)
        ])
        self.ctrl_deltas = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.n_ctrl * 2))
            for _ in range(cfg.n_dec_layers)
        ])
        self.cls_heads = nn.ModuleList([nn.Linear(d, cfg.n_string_classes) for _ in range(cfg.n_dec_layers)])
        self.attr_head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 4))

        # Multi-hypothesis mixture branch (K = 3 ranked control-point modes)
        self.hyp_delta = nn.Sequential(
            nn.Linear(d, 128), nn.GELU(), nn.Linear(128, cfg.n_hypotheses * cfg.n_ctrl * 2)
        )
        self.hyp_score = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, cfg.n_hypotheses))

        # 6. TopoLogic Geometric + Semantic Lane Connectivity Head
        self.topo_head = TopoLogicHead(d, use_geom=cfg.use_topologic_geom)

        # 7. Arrow & Scene Environment Heads
        self.arrow_xy = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 2))
        self.arrow_dir = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 2))
        self.arrow_cls = nn.Linear(d, cfg.n_arrow_classes)
        self.env_head = nn.Sequential(
            nn.Linear(c4, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, cfg.n_env_classes)
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """x: (B, 16, 320, 160) -> complete dict of dense fields, B-splines, topology, arrows, envs."""
        B = x.shape[0]
        f1 = self.stem(x)       # 160x80
        f2 = self.stage2(f1)    # 80x40
        f3 = self.stage3(f2)    # 40x20
        f4 = self.stage4(f3)    # 20x10

        # Global imagination bottleneck
        h4, w4 = f4.shape[-2:]
        tok4 = f4.flatten(2).transpose(1, 2)  # (B, 200, c4)
        pos4 = build_2d_sincos_pos(h4, w4, tok4.shape[-1], x.device, tok4.dtype)
        if self.cfg.use_imagination_bottleneck:
            tok4 = self.bottleneck(tok4 + pos4)
        f4_ctx = tok4.transpose(1, 2).reshape(B, -1, h4, w4)

        # Global scene environment classification from bottleneck context
        env_logits = self.env_head(tok4.mean(dim=1))

        # FPN top-down decoding
        p4 = self.lat4(f4_ctx)
        p3 = self.fpn3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.fpn2(
            torch.cat(
                [F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False), self.lat2(f2)],
                dim=1,
            )
        )

        # Dense string-field predictions at 1/4 resolution (80x40)
        drivable_logit = self.head_drivable(p2).squeeze(1)
        centerline_logit = self.head_centerline(p2).squeeze(1)
        boundary_logit = self.head_boundary(p2)
        gauge_vec = F.normalize(self.head_gauge(p2), dim=1, eps=1e-4)
        vertex_logit = self.head_vertices(p2)
        epistemic_logit = self.head_epistemic(p2).squeeze(1)

        # Multi-scale BEV memory tokens for Transformer Decoder: 1/16 (200) + pooled 1/8 (200) = 400 tokens
        p3_pool = F.avg_pool2d(p3, 2)  # 20x10
        mem4 = p4.flatten(2).transpose(1, 2) + build_2d_sincos_pos(h4, w4, self.cfg.d_model, x.device, p4.dtype)
        mem3 = p3_pool.flatten(2).transpose(1, 2) + build_2d_sincos_pos(
            p3_pool.shape[-2], p3_pool.shape[-1], self.cfg.d_model, x.device, p3.dtype
        )
        memory = torch.cat([mem4, mem3], dim=1)  # (B, 400, D)

        # Joint String + Arrow queries
        q_s = self.string_queries.weight.unsqueeze(0).expand(B, -1, -1)
        q_a = self.arrow_queries.weight.unsqueeze(0).expand(B, -1, -1)
        q = torch.cat([q_s, q_a], dim=1)  # (B, Q_L + Q_A, D)

        Q_L = self.cfg.n_string_queries
        ctrl_logit = self.ctrl_init(q_s).view(B, Q_L, self.cfg.n_ctrl, 2)
        aux_ctrls: list[torch.Tensor] = []
        aux_clss: list[torch.Tensor] = []

        for l_idx, layer in enumerate(self.dec_layers):
            # Deformable B-Spline Feature Sampling: sample high-res FPN p2 (80x40) right at current control points!
            # ctrl_uv[..., 0] = normalized x (row/H), ctrl_uv[..., 1] = normalized y (col/W)
            # grid_sample expects (u_col, v_row) in [-1, 1]
            cur_uv = torch.sigmoid(ctrl_logit)
            g_samp = torch.stack([cur_uv[..., 1] * 2.0 - 1.0, cur_uv[..., 0] * 2.0 - 1.0], dim=-1)  # (B, Q_L, M, 2)
            sampled = F.grid_sample(p2.float(), g_samp.float(), mode="bilinear", align_corners=False)  # (B, 128, Q_L, M)
            sampled = sampled.permute(0, 2, 3, 1).reshape(B, Q_L, -1).to(q.dtype)
            q_s_aug = q[:, :Q_L] + self.sample_proj[l_idx](sampled)
            q = torch.cat([q_s_aug, q[:, Q_L:]], dim=1)

            q = layer(q, memory)
            q_str = q[:, :Q_L]
            ctrl_logit = ctrl_logit + self.ctrl_deltas[l_idx](q_str).view(B, Q_L, self.cfg.n_ctrl, 2)
            ctrl_uv = torch.sigmoid(ctrl_logit)
            cls_l = self.cls_heads[l_idx](q_str)
            aux_ctrls.append(ctrl_uv)
            aux_clss.append(cls_l)

        q_str = q[:, :Q_L]
        q_arr = q[:, Q_L:]
        final_ctrl = aux_ctrls[-1]
        final_cls = aux_clss[-1]
        attrs = torch.sigmoid(self.attr_head(q_str))  # [width_norm, obs_conf, imag_score, is_closed]

        # Multi-hypothesis K=3 mixture offsets around MAP control points
        hyp_d = 0.08 * torch.tanh(self.hyp_delta(q_str)).view(B, Q_L, self.cfg.n_hypotheses, self.cfg.n_ctrl, 2)
        hyp_ctrls = torch.clamp(final_ctrl.unsqueeze(2) + hyp_d, 0.0, 1.0).permute(0, 2, 1, 3, 4)  # (B, K, Q_L, M, 2)
        hyp_logits = self.hyp_score(q_str.mean(dim=1))  # (B, K)

        # TopoLogic lane-to-lane navigation links
        adj_lon_logits, adj_lat_logits = self.topo_head(q_str, final_ctrl)

        # Arrow predictions
        arr_xy = torch.sigmoid(self.arrow_xy(q_arr))
        arr_dir = F.normalize(self.arrow_dir(q_arr), dim=-1, eps=1e-4)
        arr_cls = self.arrow_cls(q_arr)

        return {
            "ctrl_uv": final_ctrl,
            "cls_logits": final_cls,
            "aux_ctrls": aux_ctrls[:-1],
            "aux_clss": aux_clss[:-1],
            "attrs": attrs,
            "hyp_ctrls": hyp_ctrls,
            "hyp_logits": hyp_logits,
            "adj_lon_logits": adj_lon_logits,
            "adj_lat_logits": adj_lat_logits,
            "arr_xy": arr_xy,
            "arr_dir": arr_dir,
            "arr_cls": arr_cls,
            "env_logits": env_logits,
            "drivable_logit": drivable_logit,
            "centerline_logit": centerline_logit,
            "boundary_logit": boundary_logit,
            "gauge_vec": gauge_vec,
            "vertex_logit": vertex_logit,
            "epistemic_logit": epistemic_logit,
        }
