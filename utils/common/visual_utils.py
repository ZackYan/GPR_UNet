import os

import numpy as np
from PIL import Image
import torch


def save_train_visual(ins, pred, target, output_dir, step):
    vis_dir = os.path.join(output_dir, "visual_train")
    os.makedirs(vis_dir, exist_ok=True)

    ins_idx = torch.argmax(ins[0], dim=0).float()
    ins_img = (ins_idx / max(1.0, float(ins.shape[1] - 1))).cpu().numpy()
    ins_img = np.stack([ins_img, ins_img, ins_img], axis=-1)
    pred_img = ((pred[0].detach().cpu().permute(1, 2, 0).numpy() + 1.0) * 0.5).clip(0, 1)
    tgt_img = ((target[0].detach().cpu().permute(1, 2, 0).numpy() + 1.0) * 0.5).clip(0, 1)

    canvas = np.concatenate([ins_img, pred_img, tgt_img], axis=1)
    Image.fromarray((canvas * 255.0).astype(np.uint8)).save(os.path.join(vis_dir, f"iter_{step:06d}.png"))


def tensor_to_uint8_rgb(x):
    arr = x.detach().cpu().permute(1, 2, 0).numpy()
    arr = ((arr + 1.0) * 0.5).clip(0, 1)
    return (arr * 255.0).astype(np.uint8)
