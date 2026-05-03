import torch
import torch.nn.functional as F
import torchvision.ops as ops
from typing import List, Tuple


# --------------------------------------------------------------------------- #
# Anchor matching                                                              #
# --------------------------------------------------------------------------- #

def match_anchors(
    anchors:    torch.Tensor,   # [Na, 4]  cx cy w h
    gt_boxes:   torch.Tensor,   # [Ng, 4]  cx cy w h
    gt_lms:     torch.Tensor,   # [Ng, 10]
    pos_thresh: float = 0.35,
    neg_thresh: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns
    -------
    labels     : [Na]   1=pos, 0=neg, -1=ignore
    box_targets: [Na, 4]
    lm_targets : [Na, 10]
    """
    Na = anchors.shape[0]
    Ng = gt_boxes.shape[0]
    device = anchors.device

    if Ng == 0:
        labels      = torch.zeros(Na, dtype=torch.long, device=device)
        box_targets = torch.zeros(Na, 4,  device=device)
        lm_targets  = torch.zeros(Na, 10, device=device)
        return labels, box_targets, lm_targets

    # Convert anchors and GT to xyxy for IoU
    def cxcywh_to_xyxy(t: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            t[:, 0] - t[:, 2] / 2,
            t[:, 1] - t[:, 3] / 2,
            t[:, 0] + t[:, 2] / 2,
            t[:, 1] + t[:, 3] / 2,
        ], dim=1)

    anc_xyxy = cxcywh_to_xyxy(anchors)   # [Na, 4]
    gt_xyxy  = cxcywh_to_xyxy(gt_boxes)  # [Ng, 4]

    iou = ops.box_iou(anc_xyxy, gt_xyxy)  # [Na, Ng]

    max_iou, best_gt = iou.max(dim=1)     # [Na], [Na]

    labels = torch.full((Na,), -1, dtype=torch.long, device=device)
    labels[max_iou < neg_thresh]  = 0
    labels[max_iou >= pos_thresh] = 1

    # Ensure every GT has at least one positive anchor
    best_anchor_per_gt = iou.argmax(dim=0)  # [Ng]
    labels[best_anchor_per_gt] = 1

    # Encode targets for all anchors (used only where label==1)
    matched_gt = gt_boxes[best_gt]     # [Na, 4]
    matched_lm = gt_lms[best_gt]       # [Na, 10]

    box_targets = encode_boxes(matched_gt, anchors)
    lm_targets  = encode_landmarks(matched_lm, anchors)

    return labels, box_targets, lm_targets


def encode_boxes(gt: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    ax, ay, aw, ah = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3]
    tx = (gt[:, 0] - ax) / aw
    ty = (gt[:, 1] - ay) / ah
    tw = torch.log(gt[:, 2] / aw + 1e-8)
    th = torch.log(gt[:, 3] / ah + 1e-8)
    return torch.stack([tx, ty, tw, th], dim=1)


def encode_landmarks(lms: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    ax, ay, aw, ah = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3]
    enc = torch.zeros_like(lms)
    enc[:, 0::2] = (lms[:, 0::2] - ax.unsqueeze(1)) / aw.unsqueeze(1)
    enc[:, 1::2] = (lms[:, 1::2] - ay.unsqueeze(1)) / ah.unsqueeze(1)
    return enc


# --------------------------------------------------------------------------- #
# Losses                                                                       #
# --------------------------------------------------------------------------- #

def focal_loss(
    logits: torch.Tensor,   # [N]
    targets: torch.Tensor,  # [N]  float 0/1
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    p   = logits.sigmoid()
    ce  = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    pt  = torch.where(targets >= 0.5, p, 1 - p)
    at  = torch.where(targets >= 0.5,
                      torch.full_like(p, alpha),
                      torch.full_like(p, 1 - alpha))
    return (at * (1 - pt).pow(gamma) * ce).sum()


def compute_loss(
    cls_preds: torch.Tensor,   # [Na]
    box_preds: torch.Tensor,   # [Na, 4]
    lm_preds:  torch.Tensor,   # [Na, 10]
    labels:    torch.Tensor,   # [Na]  1=pos, 0=neg, -1=ignore
    box_tgts:  torch.Tensor,   # [Na, 4]
    lm_tgts:   torch.Tensor,   # [Na, 10]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    pos_mask = labels == 1
    neg_mask = labels == 0
    valid    = pos_mask | neg_mask

    num_pos = pos_mask.sum().clamp(min=1).float()

    # Classification: focal loss over pos + neg anchors
    cls_targets = labels[valid].float()
    loss_cls = focal_loss(cls_preds[valid], cls_targets) / num_pos

    # Box regression: smooth L1 on positives only
    if pos_mask.any():
        loss_box = F.smooth_l1_loss(
            box_preds[pos_mask], box_tgts[pos_mask], beta=0.1, reduction='sum'
        ) / num_pos
        loss_lm = F.smooth_l1_loss(
            lm_preds[pos_mask], lm_tgts[pos_mask], beta=0.1, reduction='sum'
        ) / num_pos
    else:
        loss_box = box_preds.sum() * 0.0
        loss_lm  = lm_preds.sum() * 0.0

    return loss_cls, loss_box, loss_lm


# --------------------------------------------------------------------------- #
# Per-image loss (used in training loop)                                       #
# --------------------------------------------------------------------------- #

def image_loss(
    anchors:   torch.Tensor,   # [Na, 4]
    cls_pred:  torch.Tensor,   # [Na]
    box_pred:  torch.Tensor,   # [Na, 4]
    lm_pred:   torch.Tensor,   # [Na, 10]
    gt_anns:   torch.Tensor,   # [Ng, 14]
    lm_weight: float = 2.0,
) -> torch.Tensor:
    gt_boxes = gt_anns[:, :4]
    gt_lms   = gt_anns[:, 4:]

    labels, box_tgts, lm_tgts = match_anchors(anchors, gt_boxes, gt_lms)
    labels    = labels.to(anchors.device)
    box_tgts  = box_tgts.to(anchors.device)
    lm_tgts   = lm_tgts.to(anchors.device)

    loss_cls, loss_box, loss_lm = compute_loss(
        cls_pred, box_pred, lm_pred, labels, box_tgts, lm_tgts
    )
    return loss_cls + loss_box + lm_weight * loss_lm
