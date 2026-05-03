import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from typing import List, Tuple


class FaceDataset(Dataset):
    def __init__(self, root_dir: str, augment: bool = True):
        self.augment = augment
        self.img_paths = sorted(
            [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith('.jpg')]
        )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        ann_path = img_path.replace('.jpg', '.txt')

        img = Image.open(img_path).convert('RGB')
        img_t = TF.to_tensor(img)  # [3, H, W], values in [0, 1]

        with open(ann_path) as f:
            rows = [[float(v) for v in line.strip().split(',')]
                    for line in f if line.strip()]
        anns = torch.tensor(rows, dtype=torch.float32)  # [N, 14]

        if self.augment:
            img_t, anns = self._augment(img_t, anns)

        return img_t, anns

    def _augment(self, img: torch.Tensor, anns: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < 0.5:
            img, anns = self._hflip(img, anns)

        # Color jitter
        if random.random() < 0.8:
            img = TF.adjust_brightness(img, 1.0 + random.uniform(-0.4, 0.4))
        if random.random() < 0.8:
            img = TF.adjust_contrast(img, 1.0 + random.uniform(-0.4, 0.4))
        if random.random() < 0.5:
            img = TF.adjust_saturation(img, 1.0 + random.uniform(-0.3, 0.3))
        if random.random() < 0.3:
            img = TF.adjust_hue(img, random.uniform(-0.1, 0.1))
        img = img.clamp(0.0, 1.0)
        return img, anns

    def _hflip(self, img: torch.Tensor, anns: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, H, W = img.shape
        img = TF.hflip(img)
        a = anns.clone()

        # Flip x center of bbox
        a[:, 0] = W - anns[:, 0]

        # Flip all x landmark coords (cols 4,6,8,10,12)
        for col in [4, 6, 8, 10, 12]:
            a[:, col] = W - anns[:, col]

        # Swap left_eye <-> right_eye  (cols 4:6 <-> 6:8)
        a[:, 4:6]  = anns[:, 6:8].clone()
        a[:, 6:8]  = anns[:, 4:6].clone()
        # Swap left_mouth <-> right_mouth (cols 10:12 <-> 12:14)
        a[:, 10:12] = anns[:, 12:14].clone()
        a[:, 12:14] = anns[:, 10:12].clone()
        return img, a


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    imgs = torch.stack([b[0] for b in batch])   # [B, 3, H, W]
    anns = [b[1] for b in batch]                # list of [Ni, 14]
    return imgs, anns
