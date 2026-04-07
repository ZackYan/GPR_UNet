# gpr_unet (MSE-only)

This folder contains a simplified forward-modeling pipeline that keeps only:
- `GPRUNet` model
- MSE training objective (`loss = lambda_mse * mse`)
- test-set sampling script

All legacy multi-loss branches and unrelated training variants have been removed.

## Pretrained Assets

- Download pretrained model checkpoint:
  [gpr_unet_80k_mse.pt](https://drive.google.com/file/d/1qf_cGBd5DZINtqfmKqb1WL2fRUnx-FKG/view?usp=drive_link)
- Download sampled outputs:
  [sampling examples](https://drive.google.com/file/d/1q3pZW8CBbSmn681koBK6wNmP2ebAB1cJ/view?usp=drive_link)

## Directory Overview

- `train.py`: training entry (MSE-only)
- `sample.py`: sampling/inference entry for `test_inst`
- `models/gpr_unet/`:
  - `gpr_unet.py`: main `GPRUNet` architecture
  - `components.py`: SPADE/DSFFA blocks + `TraceAwareModule`
  - `__init__.py`: package exports
- `utils/common/`:
  - `data_utils.py`: paired dataset loader (`*_inst` + `*_img`)
  - `visual_utils.py`: training visualization helper

## Environment

Recommended conda environment:
- `PHD`

Quick check:

```bash
conda run -n PHD python -c "import torch; print(torch.__version__)"
```

Required packages:
- `torch`
- `numpy`
- `Pillow`
- `tqdm`

Install with conda (CPU-only):

```bash
conda install -n PHD pytorch numpy pillow tqdm -c pytorch
```

Install with conda (CUDA, example for CUDA 12.1):

```bash
conda install -n PHD pytorch pytorch-cuda=12.1 numpy pillow tqdm -c pytorch -c nvidia
```

Install with pip (CPU-only):

```bash
pip install torch numpy pillow tqdm
```

Install with pip (CUDA, example for CUDA 12.1):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy pillow tqdm
```

Dependency sanity check:

```bash
conda run -n PHD python -c "import torch, numpy, PIL, tqdm; print('ok', torch.__version__)"
```

CUDA availability check (optional):

```bash
conda run -n PHD python -c "import torch; print('cuda_available=', torch.cuda.is_available())"
```

## Dataset Format

`--content_root` should contain:

- `train_inst/`, `train_img/`
- `val_inst/`, `val_img/`
- `test_inst/`, `test_img/`

File names in `*_inst` and `*_img` must be paired one-to-one.

## Train 

Example:

```bash
conda run -n PHD python gpr_unet/train.py \
  --content_root "gpr_unet/datasets/forward modeling" \
  --output_dir "gpr_unet/output_dir" \
  --total_iters 12000 \
  --batch_size 2 \
  --num_workers 2 \
  --amp
```

Notes:
- Output folder pattern: `gpr_unet_<timestamp>`
- Checkpoints are saved by `--save_interval`
- Validation metrics (`val_loss`, `val_mse`, `val_mae`) are written to `val_metrics.jsonl` when validation is enabled

## Sample on Test Set

Example with the provided checkpoint:

```bash
conda run -n PHD python gpr_unet/sample.py \
  --ckpt "gpr_unet/model/gpr_unet_80k_mse.pt" \
  --content_root "gpr_unet/datasets/forward modeling" \
  --save_dir "gpr_unet/model/samples_gpr_unet_80k_mse_test"
```

Behavior:
- Reads `test_inst` under `--content_root`
- Saves RGB predictions with the same filenames to `--save_dir`

## Smoke Test Commands

Training smoke test:

```bash
conda run -n PHD python gpr_unet/train.py \
  --content_root "gpr_unet/datasets/forward modeling" \
  --output_dir "gpr_unet/output_smoke" \
  --total_iters 2 \
  --batch_size 1 \
  --num_workers 0 \
  --save_interval 1 \
  --visual_interval 1 \
  --val_interval 0 \
  --cpu
```

Sampling smoke test:

```bash
conda run -n PHD python gpr_unet/sample.py \
  --ckpt "gpr_unet/model/gpr_unet_80k_mse.pt" \
  --content_root "gpr_unet/datasets/forward modeling" \
  --save_dir "gpr_unet/output_smoke/samples_from_80k_mse" \
  --cpu
```

