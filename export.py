import torch
from model import FaceDetector


def export(checkpoint_path: str = "./best_model.pth",
           output_path: str = "./model.pt",
           score_threshold: float = 0.4,
           nms_iou: float = 0.4):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FaceDetector(score_threshold=score_threshold, nms_iou=nms_iou)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()

    print(f"Loaded checkpoint from epoch {ckpt.get('epoch')} "
          f"(score={ckpt.get('score', '?'):.4f})")

    dummy = torch.randn(1, 3, 436, 600, device=device)

    with torch.no_grad():
        out = model(dummy)
    print(f"Dummy forward output shape: {out.shape}  (expect [1, N, 14])")

    traced = torch.jit.trace(model, dummy)
    traced.save(output_path)
    print(f"Saved traced model to {output_path}")

    # Sanity check: reload and run
    loaded = torch.jit.load(output_path, map_location=device)
    loaded.eval()
    with torch.no_grad():
        out2 = loaded(dummy)
    print(f"Reloaded model output shape: {out2.shape}  -- export OK")


if __name__ == "__main__":
    export()
