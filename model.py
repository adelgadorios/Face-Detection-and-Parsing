import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import torchvision.ops as ops
from typing import List, Tuple


class FPN(nn.Module):
    def __init__(self, c3_ch: int, c4_ch: int, c5_ch: int, out_ch: int = 64):
        super().__init__()
        self.lat5 = nn.Conv2d(c5_ch, out_ch, 1)
        self.lat4 = nn.Conv2d(c4_ch, out_ch, 1)
        self.lat3 = nn.Conv2d(c3_ch, out_ch, 1)
        self.out5 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.out4 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.out3 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=(c4.shape[2], c4.shape[3]), mode='nearest')
        p3 = self.lat3(c3) + F.interpolate(p4, size=(c3.shape[2], c3.shape[3]), mode='nearest')
        return self.out3(p3), self.out4(p4), self.out5(p5)


class DetHead(nn.Module):
    def __init__(self, in_ch: int = 64, num_anchors: int = 2):
        super().__init__()
        # GroupNorm avoids BatchNorm train/eval discrepancy at batch_size=1 inference
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1),
            nn.GroupNorm(32, in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, 1, 1),
            nn.GroupNorm(32, in_ch),
            nn.ReLU(inplace=True),
        )
        self.cls = nn.Conv2d(in_ch, num_anchors,      1)
        self.reg = nn.Conv2d(in_ch, num_anchors * 4,  1)
        self.lm  = nn.Conv2d(in_ch, num_anchors * 10, 1)

    def forward(self, x: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv(x)
        return self.cls(x), self.reg(x), self.lm(x)


class FaceDetector(nn.Module):
    def __init__(self, score_threshold: float = 0.4, nms_iou: float = 0.4):
        super().__init__()
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        bb = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        feats = list(bb.features.children())
        # stage1: layers 0-6  -> stride 8,  32 ch
        # stage2: layers 7-13 -> stride 16, 96 ch
        # stage3: layers 14+  -> stride 32, 1280 ch
        self.stage1 = nn.Sequential(*feats[:7])
        self.stage2 = nn.Sequential(*feats[7:14])
        self.stage3 = nn.Sequential(*feats[14:])

        self.fpn  = FPN(32, 96, 1280, out_ch=128)
        self.head = DetHead(in_ch=128, num_anchors=2)

        self.register_buffer('anchors', self._make_anchors(436, 600))

    @torch.no_grad()
    def _make_anchors(self, img_h: int, img_w: int) -> torch.Tensor:
        strides    = [8,        16,          32]
        # Anchor sizes tuned to actual face range in dataset (58–179px w, 79–230px h)
        size_pairs = [[48, 96], [96, 192],  [192, 384]]
        rows: List[List[float]] = []
        for stride, sizes in zip(strides, size_pairs):
            fh = (img_h + stride - 1) // stride
            fw = (img_w + stride - 1) // stride
            for i in range(fh):
                for j in range(fw):
                    cx = (j + 0.5) * stride
                    cy = (i + 0.5) * stride
                    for s in sizes:
                        rows.append([cx, cy, float(s), float(s)])
        return torch.tensor(rows, dtype=torch.float32)

    def _flatten(self, cls_p: torch.Tensor, box_p: torch.Tensor, lm_p: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = cls_p[0].permute(1, 2, 0).reshape(-1)
        b = box_p[0].permute(1, 2, 0).reshape(-1, 4)
        l = lm_p[0].permute(1, 2, 0).reshape(-1, 10)
        return c, b, l

    def _decode(self, anchors: torch.Tensor,
                box_enc: torch.Tensor,
                lm_enc:  torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        ax, ay, aw, ah = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3]
        cx = box_enc[:, 0] * aw + ax
        cy = box_enc[:, 1] * ah + ay
        w  = torch.exp(box_enc[:, 2].clamp(-4.0, 4.0)) * aw
        h  = torch.exp(box_enc[:, 3].clamp(-4.0, 4.0)) * ah
        boxes = torch.stack([cx, cy, w, h], dim=1)

        lms = torch.zeros_like(lm_enc)
        lms[:, 0::2] = lm_enc[:, 0::2] * aw.unsqueeze(1) + ax.unsqueeze(1)
        lms[:, 1::2] = lm_enc[:, 1::2] * ah.unsqueeze(1) + ay.unsqueeze(1)
        return boxes, lms

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std

        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        p3, p4, p5 = self.fpn(c3, c4, c5)

        cls3, box3, lm3 = self.head(p3)
        cls4, box4, lm4 = self.head(p4)
        cls5, box5, lm5 = self.head(p5)

        c3f, b3f, l3f = self._flatten(cls3, box3, lm3)
        c4f, b4f, l4f = self._flatten(cls4, box4, lm4)
        c5f, b5f, l5f = self._flatten(cls5, box5, lm5)

        scores  = torch.cat([c3f, c4f, c5f], dim=0).sigmoid()
        box_enc = torch.cat([b3f, b4f, b5f], dim=0)
        lm_enc  = torch.cat([l3f, l4f, l5f], dim=0)

        boxes, landmarks = self._decode(self.anchors, box_enc, lm_enc)

        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

        keep     = ops.nms(boxes_xyxy, scores, self.nms_iou)
        scores_k = scores[keep]
        boxes_k  = boxes[keep]
        lms_k    = landmarks[keep]

        mask = scores_k > self.score_threshold
        det  = torch.cat([boxes_k[mask], lms_k[mask]], dim=1)  # [N, 14]
        return det.unsqueeze(0)                                  # [1, N, 14]
