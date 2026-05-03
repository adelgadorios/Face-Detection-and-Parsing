import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from model   import FaceDetector
from dataset import FaceDataset, collate_fn
from loss    import image_loss


# --------------------------------------------------------------------------- #
# Training helpers                                                             #
# --------------------------------------------------------------------------- #

def flatten_preds(model: FaceDetector,
                  cls3, box3, lm3,
                  cls4, box4, lm4,
                  cls5, box5, lm5):
    """Flatten multi-scale predictions; returns raw (un-sigmoid) tensors."""
    def flat(cp, bp, lp):
        c = cp[0].permute(1, 2, 0).reshape(-1)
        b = bp[0].permute(1, 2, 0).reshape(-1, 4)
        l = lp[0].permute(1, 2, 0).reshape(-1, 10)
        return c, b, l

    c3f, b3f, l3f = flat(cls3, box3, lm3)
    c4f, b4f, l4f = flat(cls4, box4, lm4)
    c5f, b5f, l5f = flat(cls5, box5, lm5)

    cls_pred = torch.cat([c3f, c4f, c5f], dim=0)
    box_pred = torch.cat([b3f, b4f, b5f], dim=0)
    lm_pred  = torch.cat([l3f, l4f, l5f], dim=0)
    return cls_pred, box_pred, lm_pred


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    anchors = model.anchors  # [Na, 4] on device

    for imgs, anns_list in loader:
        imgs = imgs.to(device)
        optimizer.zero_grad()

        # Forward (raw, without NMS / sigmoid for loss computation)
        x = (imgs - model.mean) / model.std
        c3 = model.stage1(x)
        c4 = model.stage2(c3)
        c5 = model.stage3(c4)
        p3, p4, p5 = model.fpn(c3, c4, c5)
        cls3, box3, lm3 = model.head(p3)
        cls4, box4, lm4 = model.head(p4)
        cls5, box5, lm5 = model.head(p5)

        batch_loss = torch.tensor(0.0, device=device)
        for b_idx, gt_anns in enumerate(anns_list):
            gt_anns = gt_anns.to(device)

            # Slice single-image predictions from batch
            def single(t):
                return t[b_idx:b_idx+1]

            cls_pred, box_pred, lm_pred = flatten_preds(
                model,
                single(cls3), single(box3), single(lm3),
                single(cls4), single(box4), single(lm4),
                single(cls5), single(box5), single(lm5),
            )
            batch_loss = batch_loss + image_loss(anchors, cls_pred, box_pred, lm_pred, gt_anns, lm_weight=2.0)

        batch_loss = batch_loss / len(anns_list)
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        total_loss += batch_loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def val_one_epoch(model, loader, device):
    model.eval()
    tp = fp = fn = 0
    kpt_acc = kpt_total = 0

    for imgs, anns_list in loader:
        imgs = imgs.to(device)
        for b_idx, gt_anns in enumerate(anns_list):
            out   = model(imgs[b_idx:b_idx+1])  # [1, N, 14]
            preds = out[0].cpu().numpy()
            gts   = gt_anns.numpy()

            local_tp = 0
            for d in gts:
                best_acc = 0
                matched  = False
                for o in preds:
                    iou = _iou(d[:4], o[:4])
                    if iou >= 0.5:
                        matched = True
                        d_eye = ((d[4]-d[6])**2 + (d[5]-d[7])**2) ** 0.5 + 1e-8
                        acc = sum(
                            (((d[4+k*2]-o[4+k*2])**2 + (d[5+k*2]-o[5+k*2])**2)**0.5 / d_eye < 0.1)
                            for k in range(5)
                        )
                        best_acc = max(best_acc, acc)
                if matched:
                    tp += 1; local_tp += 1
                    kpt_acc += best_acc; kpt_total += 5
                else:
                    fn += 1
            if local_tp > len(preds):
                tp -= local_tp - len(preds)
                local_tp = len(preds)
            fp += len(preds) - local_tp

    if tp + fp == 0 or tp + fn == 0:
        return 0.0, 0.0
    P = tp / (tp + fp)
    R = tp / (tp + fn)
    F = 2 * P * R / (P + R + 1e-8)
    return F, kpt_acc / (kpt_total + 1e-8)


def _iou(a, b):
    x1, y1, w1, h1 = a
    x2, y2, w2, h2 = b
    x1a, y1a, x2a, y2a = x1-w1/2, y1-h1/2, x1+w1/2, y1+h1/2
    x1b, y1b, x2b, y2b = x2-w2/2, y2-h2/2, x2+w2/2, y2+h2/2
    xi  = max(x1a, x1b); xi_ = min(x2a, x2b)
    yi  = max(y1a, y1b); yi_ = min(y2a, y2b)
    if xi >= xi_ or yi >= yi_:
        return 0.0
    inter = (xi_-xi) * (yi_-yi)
    union = w1*h1 + w2*h2 - inter
    return inter / (union + 1e-8)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main():
    DATA_DIR  = "./train/train"
    EPOCHS    = 80
    BATCH     = 8
    LR        = 1e-4
    WARMUP    = 5
    VAL_RATIO = 0.1
    SAVE_PATH = "./best_model.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Two separate instances so augment flag doesn't bleed across splits
    trn_full = FaceDataset(DATA_DIR, augment=True)
    val_full  = FaceDataset(DATA_DIR, augment=False)

    n       = len(trn_full)
    val_n   = max(1, int(n * VAL_RATIO))
    g       = torch.Generator().manual_seed(42)
    perm    = torch.randperm(n, generator=g).tolist()
    trn_ds  = Subset(trn_full, perm[val_n:])
    val_ds  = Subset(val_full, perm[:val_n])

    trn_loader = DataLoader(trn_ds, batch_size=BATCH, shuffle=True,
                            num_workers=2, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=2, collate_fn=collate_fn)

    model = FaceDetector(score_threshold=0.4, nms_iou=0.4).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP)

    def warmup_lr(ep):
        return min(1.0, ep / WARMUP)
    warmup_sched = optim.lr_scheduler.LambdaLR(optimizer, warmup_lr)

    best_score = -1.0
    for epoch in range(1, EPOCHS + 1):
        trn_loss = train_one_epoch(model, trn_loader, optimizer, device)
        if epoch <= WARMUP:
            warmup_sched.step()
        else:
            scheduler.step()

        if epoch % 5 == 0 or epoch == EPOCHS:
            F, acc = val_one_epoch(model, val_loader, device)
            score  = 0.5 * F + 0.5 * acc
            print(f"Epoch {epoch:3d}/{EPOCHS}  loss={trn_loss:.4f}  "
                  f"F={F:.4f}  LM_acc={acc:.4f}  score={score:.4f}")
            if score > best_score:
                best_score = score
                torch.save({'epoch': epoch, 'model': model.state_dict(),
                            'score': score}, SAVE_PATH)
                print(f"  -> saved (best={best_score:.4f})")
        else:
            print(f"Epoch {epoch:3d}/{EPOCHS}  loss={trn_loss:.4f}")

    print(f"\nTraining complete. Best combined score: {best_score:.4f}")


if __name__ == "__main__":
    main()
