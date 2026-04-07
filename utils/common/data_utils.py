import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ForwardPairDataset(Dataset):
    """
    Unified dataset for all forward-modeling networks.
    Expects split folders under content_root:
      train_inst/train_img, val_inst/val_img, test_inst/test_img

    Data convention (applies to all models):
      - *_inst: semantic label maps (single-channel class index images)
      - *_img: paired GPR simulation images (RGB B-scan targets)
    """

    def __init__(self, content_root, split="train", image_size=256, num_classes=14):
        self.image_size = image_size
        self.num_classes = num_classes
        self.inst_dir = os.path.join(content_root, f"{split}_inst")
        self.img_dir = os.path.join(content_root, f"{split}_img")

        if not os.path.isdir(self.inst_dir) or not os.path.isdir(self.img_dir):
            raise FileNotFoundError(f"Missing {split}_inst or {split}_img in {content_root}")

        self.inst_paths = sorted(
            set(glob.glob(os.path.join(self.inst_dir, "*.png")) + glob.glob(os.path.join(self.inst_dir, "*.PNG")))
        )
        if not self.inst_paths:
            raise RuntimeError(f"No PNG found in {self.inst_dir}")

    def __len__(self):
        return len(self.inst_paths)

    def __getitem__(self, idx):
        inst_path = self.inst_paths[idx]
        name = os.path.basename(inst_path)
        img_path = os.path.join(self.img_dir, name)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Paired target not found: {img_path}")

        inst = Image.open(inst_path).convert("L").resize((self.image_size, self.image_size), Image.NEAREST)
        img = Image.open(img_path).convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)

        inst_np = np.array(inst, dtype=np.int64)
        inst_np = np.clip(inst_np, 0, self.num_classes - 1)
        inst_oh = np.eye(self.num_classes, dtype=np.float32)[inst_np]
        inst_oh = np.transpose(inst_oh, (2, 0, 1))

        img_np = np.array(img, dtype=np.float32) / 255.0
        img_np = img_np * 2.0 - 1.0
        img_np = np.transpose(img_np, (2, 0, 1))

        return torch.from_numpy(inst_oh), torch.from_numpy(img_np), name
