import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm




def _load_model(device: torch.device, image_size: int, num_classes: int, base_ch: int, ckpt_path: str):
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    gpr_pkg_root = repo_root / "gpr_unet"
    pm_pkg_root = repo_root / "photopen_minimal"

    for p in (str(repo_root), str(gpr_pkg_root), str(pm_pkg_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    models_pkg = types.ModuleType("models")
    models_pkg.__path__ = [str(gpr_pkg_root / "models"), str(pm_pkg_root / "models")]
    sys.modules["models"] = models_pkg

    from models.gpr_unet import GPRUNet

    model = GPRUNet(
        in_channels=num_classes,
        out_channels=3,
        base_channels=base_ch,
        image_size=image_size,
        fusion_channels=16,
        fusion_heads=4,
        attn_downsample=4,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _inst_to_onehot(inst_path: str, image_size: int, num_classes: int) -> torch.Tensor:
    inst = Image.open(inst_path).convert("L").resize((image_size, image_size), Image.NEAREST)
    inst_np = np.array(inst, dtype=np.int64)
    inst_np = np.clip(inst_np, 0, num_classes - 1)
    inst_oh = np.eye(num_classes, dtype=np.float32)[inst_np]
    inst_oh = np.transpose(inst_oh, (2, 0, 1))
    return torch.from_numpy(inst_oh).unsqueeze(0)


def _pred_to_uint8(pred: torch.Tensor) -> np.ndarray:
    # model output is expected in [-1, 1], convert to RGB uint8
    pred = pred.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
    pred = ((pred + 1.0) * 0.5).clip(0.0, 1.0)
    return (pred * 255.0).astype(np.uint8)


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    test_inst_dir = os.path.join(args.content_root, "test_inst")
    if not os.path.isdir(test_inst_dir):
        raise FileNotFoundError(f"Not found: {test_inst_dir}")

    names = sorted(
        [p for p in os.listdir(test_inst_dir) if p.lower().endswith(".png")]
    )
    if not names:
        raise RuntimeError(f"No PNG files found in {test_inst_dir}")

    model = _load_model(
        device=device,
        image_size=args.image_size,
        num_classes=args.num_classes,
        base_ch=args.base_ch,
        ckpt_path=args.ckpt,
    )

    with torch.no_grad():
        for name in tqdm(names, desc="Sampling-test", unit="img"):
            inst_path = os.path.join(test_inst_dir, name)
            ins = _inst_to_onehot(inst_path, args.image_size, args.num_classes).to(device)
            pred = model(ins)
            pred_uint8 = _pred_to_uint8(pred)
            Image.fromarray(pred_uint8).save(os.path.join(args.save_dir, name))

    print(f"Saved {len(names)} predictions to: {os.path.abspath(args.save_dir)}")


def parse_args():
    parser = argparse.ArgumentParser("Sample GPR-UNet checkpoint on forward-modeling test set")
    parser.add_argument(
        "--content_root",
        type=str,
        default=r"gpr_unet/datasets/forward modeling",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=r"gpr_unet/model/gpr_unet_80k_mse.pt",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=r"gpr_unet/model/samples_gpr_unet_80k_mse_test",
    )
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=14)
    parser.add_argument("--base_ch", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
