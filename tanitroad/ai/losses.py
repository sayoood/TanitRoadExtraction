"""Physics-Informed & Hungarian Bipartite Losses for TanitAI-StringFormer.

Includes:
  1. Hungarian optimal bipartite matching on (L1 B-spline control-point error + tangent cosine + class prob)
  2. Differentiable Polyakov-Willmore curvature (||D2 C||^2) & Clothoid smoothness (||D3 C||^2) regularizer
  3. TopoLogic focal adjacency loss on matched (src, dst) pairs + lateral neighbor loss
  4. Multi-task dense string-field losses (Dice + BCE on drivable_completed, centerline_ridge, D-brane
     boundaries, cobordism vertices, masked cosine on U(1) gauge field, calibrated BCE on epistemic map)
  5. Arrow Hungarian loss & 12-class environment BCE loss
  6. Self-Supervised Real-Clip Ego-Future Consistency Loss (for domain adaptation on real Tanit clips!).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    )
    prob = torch.sigmoid(logits)
    inter = (prob * targets).sum(dim=(-2, -1))
    denom = prob.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    return bce + dice.mean()


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    at = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (at * ((1.0 - pt) ** gamma) * ce).mean()


def polyakov_willmore_spline_loss(ctrl_uv: torch.Tensor) -> torch.Tensor:
    """Differentiable Willmore (2nd diff) + Clothoid (3rd diff) smoothness energy on B-spline control points."""
    scale = torch.tensor([128.0, 64.0], device=ctrl_uv.device, dtype=ctrl_uv.dtype)
    c = ctrl_uv * scale  # metres
    d1 = c[..., 1:, :] - c[..., :-1, :]
    d2 = d1[..., 1:, :] - d1[..., :-1, :]
    d3 = d2[..., 1:, :] - d2[..., :-1, :]
    # Normalize by segment length so long straight highways aren't unfairly penalized vs short turns
    seg_len = torch.linalg.norm(d1, dim=-1).mean(dim=-1, keepdim=True).clamp_min(2.0)
    willmore = (d2.pow(2).sum(dim=-1) / (seg_len.pow(2))).mean()
    clothoid = (d3.pow(2).sum(dim=-1) / (seg_len.pow(2))).mean()
    return 0.6 * willmore + 0.4 * clothoid


@torch.no_grad()
def hungarian_match_strings(
    pred_ctrl: torch.Tensor,
    pred_cls_logits: torch.Tensor,
    gt_ctrl: torch.Tensor,
    gt_cls: torch.Tensor,
    gt_valid: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return list of (pred_idx, gt_idx) optimal bipartite matches for each batch element."""
    B, Q = pred_ctrl.shape[:2]
    probs = torch.softmax(pred_cls_logits.float(), dim=-1)
    matches = []
    for b in range(B):
        v = gt_valid[b]
        n_gt = int(v.sum().item())
        if n_gt == 0:
            matches.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
            continue
        gc = gt_ctrl[b, v].float()      # (G, M, 2)
        gl = gt_cls[b, v].long()        # (G,)
        pc = pred_ctrl[b].float()       # (Q, M, 2)
        # Cost matrix (Q, G): L1 control-point distance (forward) + class negative prob
        dist = torch.cdist(pc.reshape(Q, -1), gc.reshape(n_gt, -1), p=1) / float(pc.shape[1] * 2)
        cls_cost = -probs[b][:, gl]
        cost = (5.0 * dist + 1.2 * cls_cost).cpu().numpy()
        r_ind, c_ind = linear_sum_assignment(cost)
        gt_slots = torch.nonzero(v, as_tuple=False).squeeze(-1)[c_ind]
        matches.append((torch.as_tensor(r_ind, dtype=torch.long), gt_slots.cpu()))
    return matches


class StringFormerLoss(nn.Module):
    """Unified multi-task, physics-informed loss for TanitAI-StringFormer."""

    def __init__(self, use_polyakov: bool = True, use_dense_aux: bool = True):
        super().__init__()
        self.use_polyakov = use_polyakov
        self.use_dense_aux = use_dense_aux
        self.register_buffer("cls_weights", torch.tensor([0.65, 1.0, 1.35, 1.9, 1.0, 1.2]))

    def _layer_string_loss(
        self,
        pred_ctrl: torch.Tensor,
        pred_cls: torch.Tensor,
        gt_ctrl: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        matches = hungarian_match_strings(pred_ctrl, pred_cls, gt_ctrl, gt_cls, gt_valid)
        B, Q = pred_ctrl.shape[:2]
        device = pred_ctrl.device
        tgt_cls = torch.zeros((B, Q), dtype=torch.long, device=device)

        geom_losses = []
        tng_losses = []
        for b, (pi, gi) in enumerate(matches):
            if len(pi) == 0:
                continue
            pi_d, gi_d = pi.to(device), gi.to(device)
            tgt_cls[b, pi_d] = gt_cls[b, gi_d]
            pc = pred_ctrl[b, pi_d]
            gc = gt_ctrl[b, gi_d]
            geom_losses.append(F.smooth_l1_loss(pc, gc, beta=0.02))
            # Tangent alignment loss along control polygon
            pt = F.normalize(pc[:, 1:] - pc[:, :-1], dim=-1, eps=1e-4)
            gt_t = F.normalize(gc[:, 1:] - gc[:, :-1], dim=-1, eps=1e-4)
            tng_losses.append((1.0 - (pt * gt_t).sum(dim=-1)).mean())

        loss_cls = F.cross_entropy(pred_cls.transpose(1, 2), tgt_cls, weight=self.cls_weights.to(device))
        loss_geom = torch.stack(geom_losses).mean() if geom_losses else pred_ctrl.sum() * 0.0
        loss_tng = torch.stack(tng_losses).mean() if tng_losses else pred_ctrl.sum() * 0.0
        return loss_cls, 6.5 * loss_geom + 0.8 * loss_tng, matches

    def forward(self, out: dict, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = out["ctrl_uv"].device
        gt_ctrl = batch["str_ctrl"].to(device)
        gt_cls = batch["str_cls"].to(device)
        gt_valid = batch["str_valid"].to(device)
        gt_attrs = batch["str_attrs"].to(device)

        # 1. Final decoder layer matching & loss
        l_cls, l_geom, matches = self._layer_string_loss(out["ctrl_uv"], out["cls_logits"], gt_ctrl, gt_cls, gt_valid)

        # Auxiliary intermediate decoder layers (Look-Forward-Twice supervision)
        l_aux = torch.tensor(0.0, device=device)
        for ac, al in zip(out["aux_ctrls"], out["aux_clss"]):
            lc_i, lg_i, _ = self._layer_string_loss(ac, al, gt_ctrl, gt_cls, gt_valid)
            l_aux = l_aux + 0.35 * (lc_i + lg_i)

        # 2. Attribute regression + Polyakov-Willmore smoothness + Multi-Hypothesis winner-takes-all
        attr_losses, poly_losses, hyp_losses = [], [], []
        topo_lon_losses, topo_lat_losses = [], []
        adj_lon_gt = batch["adj_lon"].to(device)
        adj_lat_gt = batch["adj_lat"].to(device)

        for b, (pi, gi) in enumerate(matches):
            if len(pi) == 0:
                continue
            pi_d, gi_d = pi.to(device), gi.to(device)
            attr_losses.append(F.l1_loss(out["attrs"][b, pi_d], gt_attrs[b, gi_d]))
            if self.use_polyakov:
                poly_losses.append(polyakov_willmore_spline_loss(out["ctrl_uv"][b, pi_d]))

            # Multi-hypothesis winner-takes-all loss (encourages calibrated mode diversity around GT)
            hc = out["hyp_ctrls"][b, :, pi_d]  # (K, M_match, 8, 2)
            gc = gt_ctrl[b, gi_d].unsqueeze(0) # (1, M_match, 8, 2)
            per_k = (hc - gc).abs().mean(dim=(1, 2, 3))  # (K,)
            best_k = int(per_k.argmin().item())
            hyp_losses.append(per_k[best_k] + 0.25 * F.cross_entropy(out["hyp_logits"][b : b + 1], torch.tensor([best_k], device=device)))

            # TopoLogic directed adjacency supervision on matched lane pairs
            if len(pi) >= 2:
                pred_lon = out["adj_lon_logits"][b][pi_d][:, pi_d]
                tgt_lon = adj_lon_gt[b][gi_d][:, gi_d]
                pred_lat = out["adj_lat_logits"][b][pi_d][:, pi_d]
                tgt_lat = adj_lat_gt[b][gi_d][:, gi_d]
                topo_lon_losses.append(focal_bce_loss(pred_lon, tgt_lon, alpha=0.80, gamma=2.0))
                topo_lat_losses.append(focal_bce_loss(pred_lat, tgt_lat, alpha=0.75, gamma=2.0))

        l_attr = torch.stack(attr_losses).mean() if attr_losses else torch.tensor(0.0, device=device)
        l_poly = torch.stack(poly_losses).mean() if poly_losses else torch.tensor(0.0, device=device)
        l_hyp = torch.stack(hyp_losses).mean() if hyp_losses else torch.tensor(0.0, device=device)
        l_topo = (
            (torch.stack(topo_lon_losses).mean() if topo_lon_losses else torch.tensor(0.0, device=device))
            + 0.7 * (torch.stack(topo_lat_losses).mean() if topo_lat_losses else torch.tensor(0.0, device=device))
        )

        # 3. Arrow Hungarian matching & loss
        arr_xy_gt = batch["arr_xy"].to(device)
        arr_dir_gt = batch["arr_dir"].to(device)
        arr_cls_gt = batch["arr_cls"].to(device)
        arr_valid = batch["arr_valid"].to(device)
        B, QA = out["arr_xy"].shape[:2]
        tgt_acls = torch.zeros((B, QA), dtype=torch.long, device=device)
        arr_geo_losses = []
        for b in range(B):
            av = arr_valid[b]
            na = int(av.sum().item())
            if na == 0:
                continue
            with torch.no_grad():
                cost = torch.cdist(out["arr_xy"][b].float(), arr_xy_gt[b, av].float(), p=1).cpu().numpy()
                ri, ci = linear_sum_assignment(cost)
            gi_a = torch.nonzero(av, as_tuple=False).squeeze(-1)[ci].to(device)
            pi_a = torch.as_tensor(ri, dtype=torch.long, device=device)
            tgt_acls[b, pi_a] = arr_cls_gt[b, gi_a] + 1  # shift +1 (0=background)
            arr_geo_losses.append(
                F.l1_loss(out["arr_xy"][b, pi_a], arr_xy_gt[b, gi_a])
                + 0.4 * (1.0 - (out["arr_dir"][b, pi_a] * arr_dir_gt[b, gi_a]).sum(-1)).mean()
            )
        aw = torch.ones(out["arr_cls"].shape[-1], device=device)
        aw[0] = 0.2
        l_arr = 0.6 * F.cross_entropy(out["arr_cls"].transpose(1, 2), tgt_acls, weight=aw) + (
            2.5 * torch.stack(arr_geo_losses).mean() if arr_geo_losses else 0.0
        )

        # 4. Global scene environment classification loss
        l_env = F.binary_cross_entropy_with_logits(out["env_logits"], batch["env_vec"].to(device))

        # 5. Dense multi-task String-Field supervision (imagination, ridges, boundaries, U(1) gauge, vertices, epistemic)
        if self.use_dense_aux:
            l_drv = dice_bce_loss(out["drivable_logit"], batch["tgt_drivable"].to(device), pos_weight=1.5)
            l_cl = dice_bce_loss(out["centerline_logit"], batch["tgt_centerline"].to(device), pos_weight=3.0)
            l_bd = dice_bce_loss(out["boundary_logit"], batch["tgt_boundary"].to(device), pos_weight=3.0)
            l_vtx = dice_bce_loss(out["vertex_logit"], batch["tgt_vertices"].to(device), pos_weight=4.0)
            l_epi = F.binary_cross_entropy_with_logits(out["epistemic_logit"], batch["tgt_epistemic"].to(device))
            gmask = batch["tgt_gauge_mask"].to(device)
            gcos = (out["gauge_vec"] * batch["tgt_gauge"].to(device)).sum(dim=1)
            l_gauge = ((1.0 - gcos) * gmask).sum() / gmask.sum().clamp_min(1.0)
            l_dense = 1.0 * l_drv + 1.4 * l_cl + 0.8 * l_bd + 0.9 * l_vtx + 0.8 * l_gauge + 0.6 * l_epi
        else:
            l_dense = torch.tensor(0.0, device=device)

        total = (
            1.4 * l_cls
            + 1.8 * l_geom
            + l_aux
            + 0.7 * l_attr
            + 0.25 * l_poly
            + 0.6 * l_hyp
            + 3.0 * l_topo
            + 0.8 * l_arr
            + 0.7 * l_env
            + 1.2 * l_dense
        )
        return {
            "total": total,
            "cls": l_cls.detach(),
            "geom": l_geom.detach(),
            "polyakov": l_poly.detach(),
            "topo": l_topo.detach(),
            "dense": l_dense.detach(),
            "env": l_env.detach(),
        }


def self_supervised_ego_future_loss(
    ctrl_uv: torch.Tensor,
    cls_logits: torch.Tensor,
    future_ego_uv: torch.Tensor,
) -> torch.Tensor:
    """Self-supervised domain adaptation loss on real TanitMapping clips with no vector GT.

    Every real clip's actual future ego trajectory MUST lie along at least one predicted
    high-confidence centerline string! Pulls the soft-min distance from future ego points
    to the predicted B-spline control curves toward zero.
    """
    # ctrl_uv: (B, Q, M, 2), future_ego_uv: (B, T_fut, 2)
    B, Q, M, _ = ctrl_uv.shape
    lane_prob = torch.softmax(cls_logits, dim=-1)[..., 1:4].sum(dim=-1)  # (B, Q) prob of centerline/roundabout
    # Distance from each future ego point to every control point of every query
    # (B, T_fut, Q, M)
    diff = future_ego_uv[:, :, None, None, :] - ctrl_uv[:, None, :, :, :]
    dist = torch.linalg.norm(diff, dim=-1).min(dim=-1).values  # (B, T_fut, Q)
    # Weight by existence probability so only confident lane queries explain the future path
    eff_dist = dist + 0.5 * (1.0 - lane_prob[:, None, :])
    min_dist = eff_dist.min(dim=-1).values  # (B, T_fut)
    return min_dist.mean()
