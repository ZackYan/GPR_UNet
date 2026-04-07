import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

def _bootstrap_import_paths() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    gpr_pkg_root = repo_root / "gpr_unet"
    pm_pkg_root = repo_root / "photopen_minimal"
    for p in (str(repo_root), str(gpr_pkg_root), str(pm_pkg_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    models_pkg = types.ModuleType("models")
    # Prefer local gpr_unet models; keep photopen_minimal as fallback for shared modules.
    models_pkg.__path__ = [str(gpr_pkg_root / "models"), str(pm_pkg_root / "models")]
    sys.modules["models"] = models_pkg


_bootstrap_import_paths()

from models.gpr_unet import GPRUNet
from utils.common.data_utils import ForwardPairDataset
from utils.common.visual_utils import save_train_visual


def build_model(args):
    return GPRUNet(
        in_channels=args.num_classes,
        out_channels=3,
        base_channels=args.base_ch,
        image_size=args.image_size,
        fusion_channels=args.gpr_fusion_channels,
        fusion_heads=args.gpr_fusion_heads,
        attn_downsample=args.gpr_attn_downsample,
    )


def _evaluate_on_val(model, loader, device, args, amp_enabled):
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_mae = 0.0
    seen = 0
    with torch.no_grad():
        for i, (ins, target, _) in enumerate(loader):
            if args.val_max_batches > 0 and i >= args.val_max_batches:
                break
            ins = ins.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            b = ins.shape[0]
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pred = model(ins)
                mse = F.mse_loss(pred, target, reduction="mean")
                mae = F.l1_loss(pred, target, reduction="mean")
                loss = args.lambda_mse * mse

            total_loss += loss.item() * b
            total_mse += mse.item() * b
            total_mae += mae.item() * b
            seen += b
    model.train()
    if seen == 0:
        raise RuntimeError("Validation loader produced zero samples.")
    return {
        "val_loss": total_loss / seen,
        "val_mse": total_mse / seen,
        "val_mae": total_mae / seen,
        "val_samples": seen,
    }


def train(args):
    content_root = args.content_root

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = ForwardPairDataset(
        content_root=content_root,
        split="train",
        image_size=args.image_size,
        num_classes=args.num_classes,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = None
    if args.val_interval > 0:
        val_dataset = ForwardPairDataset(
            content_root=content_root,
            split="val",
            image_size=args.image_size,
            num_classes=args.num_classes,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=(args.val_batch_size if args.val_batch_size > 0 else args.batch_size),
            shuffle=False,
            num_workers=(args.val_num_workers if args.val_num_workers >= 0 else args.num_workers),
            drop_last=False,
        )

    model = build_model(args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    amp_enabled = device.type == "cuda" and args.amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    run_tag = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    output_dir = os.path.join(args.output_dir, f"gpr_unet_{run_tag}")
    os.makedirs(output_dir, exist_ok=True)
    val_log_path = os.path.join(output_dir, "val_metrics.jsonl")
    best_val_loss = None

    step = 0
    if args.load_path:
        state = torch.load(args.load_path, map_location=device)
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
            if args.resume_optimizer and "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
            if "step" in state:
                step = int(state["step"])
        else:
            model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.load_path} (start_step={step})")

    model.train()
    pbar = tqdm(total=args.total_iters, initial=min(step, args.total_iters), desc="Training", unit="iter")
    while step < args.total_iters:
        for ins, target, _ in loader:
            if step >= args.total_iters:
                break
            step += 1
            ins = ins.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pred = model(ins)
                mse = F.mse_loss(pred, target, reduction="mean")
                mae = F.l1_loss(pred, target, reduction="mean")
                loss = args.lambda_mse * mse

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if step % args.visual_interval == 0:
                save_train_visual(ins, pred, target, output_dir, step)
            if step % args.save_interval == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "args": vars(args),
                    },
                    os.path.join(output_dir, f"iter_{step}_checkpoint.pt"),
                )

            if val_loader is not None and step % args.val_interval == 0:
                val_metrics = _evaluate_on_val(model, val_loader, device, args, amp_enabled)
                val_metrics["step"] = step
                with open(val_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(val_metrics, ensure_ascii=True) + "\n")
                print(
                    f"[VAL] step={step} loss={val_metrics['val_loss']:.4f} "
                    f"mse={val_metrics['val_mse']:.4f} mae={val_metrics['val_mae']:.4f}"
                )
                if best_val_loss is None or val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "args": vars(args),
                            "val_metrics": val_metrics,
                        },
                        os.path.join(output_dir, "best_val_checkpoint.pt"),
                    )

            pbar.update(1)
            pbar.set_postfix(
                mse=f"{mse.item():.4f}",
                mae=f"{mae.item():.4f}",
                total=f"{loss.item():.4f}",
            )
    pbar.close()
    print(f"Done. Output: {os.path.abspath(output_dir)}")


def parse_args():
    parser = argparse.ArgumentParser("gpr_unet train (MSE-only)")
    parser.add_argument(
        "--content_root",
        type=str,
        required=True,
        help="Dataset root with *_inst (semantic maps) and *_img (paired GPR simulation images).",
    )
    parser.add_argument("--output_dir", type=str, default="output_dir")
    parser.add_argument("--total_iters", type=int, default=12000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=14)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--load_path", type=str, default=None)
    parser.add_argument("--resume_optimizer", action="store_true")
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--visual_interval", type=int, default=200)
    parser.add_argument(
        "--val_interval",
        type=int,
        default=2000,
        help="Run validation every N iterations. Set <=0 to disable.",
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=0,
        help="Validation batch size; 0 means use training batch_size.",
    )
    parser.add_argument(
        "--val_num_workers",
        type=int,
        default=-1,
        help="Validation dataloader workers; -1 means use training num_workers.",
    )
    parser.add_argument(
        "--val_max_batches",
        type=int,
        default=0,
        help="Limit validation batches for speed; 0 means full val split.",
    )

    parser.add_argument("--lambda_mse", type=float, default=1.0)
    parser.add_argument("--base_ch", type=int, default=32)
    parser.add_argument("--gpr_fusion_channels", type=int, default=16)
    parser.add_argument("--gpr_fusion_heads", type=int, default=4)
    parser.add_argument("--gpr_attn_downsample", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
