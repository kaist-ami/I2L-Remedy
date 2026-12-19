# nuScenes training and segmentation

Run from the repository root on Linux x86-64. Use `/data/nuscenes` below or substitute your dataset path.

## Environment

For Blackwell GPUs, follow the [CUDA 12.8 setup](blackwell/README.md) instead.

### CUDA 11.1

Use a compatible GPU, CUDA 11.1 toolkit (`nvcc`), C++ compiler and the pinned pip version.

```bash
git clone https://github.com/valeoai/SLidR.git ../SLidR
git -C ../SLidR switch --detach 7e47b91fd52f5b473650baeff7725b87a6f4f2c1
conda env create -f experiments/environment.yml
conda activate i2l-train
nvcc --version
python -c 'import torch; assert torch.version.cuda == "11.1" and torch.cuda.is_available()'
python -m pip install --no-build-isolation --no-cache-dir --no-deps \
  --global-option=--blas=openblas --global-option="--blas_include_dirs=$CONDA_PREFIX/include" \
  MinkowskiEngine==0.5.4
python -m pip check
python -c 'import torch, MinkowskiEngine as ME; assert ME.is_cuda_available()'
```

## Inputs and checks

1. [Prepare PPM and SLIC](../preprocessing/README.md) and install nuScenes lidarseg.
2. Save the [MoCo v2 ResNet-50 checkpoint](https://dl.fbaipublicfiles.com/moco/moco_checkpoints/moco_v2_800ep/moco_v2_800ep_pretrain.pth.tar) as `weights/moco_v2.pt`. Only load trusted weights and caches.

On Blackwell, keep `i2l-cu128` active and replace `python` with `bash experiments/blackwell/python.sh` throughout.

```bash
python experiments/check.py --slidr ../SLidR
python experiments/check.py --slidr ../SLidR --backbones
python experiments/check.py --slidr ../SLidR --root /data/nuscenes
python experiments/run.py pretrain --slidr ../SLidR --root /data/nuscenes \
  --output runs/smoke --gpus 1 --batch-size 1 --workers 0 --smoke
```

## Run

Start both downstream runs from the same pretrained model. Use fresh output directories.

```bash
python experiments/run.py pretrain --slidr ../SLidR --root /data/nuscenes \
  --output runs/pretrain
python experiments/run.py linear --slidr ../SLidR --root /data/nuscenes \
  --weights runs/pretrain/model.pt --output runs/linear
python experiments/run.py finetune --slidr ../SLidR --root /data/nuscenes \
  --weights runs/pretrain/model.pt --output runs/finetune
```

| Stage | Epochs | Training data | GPUs |
| --- | ---: | --- | ---: |
| [Pretraining](configs/pretrain.yaml) | 50 | 600 train / 100 verification scenes | 4 (default), 2, or 1 |
| [Linear probing](configs/linear.yaml) | 50 | 100% | 1 |
| [Fine-tuning](configs/finetune.yaml) | 100 | 1% (every 100th scene) | 1 |

For two GPUs, add `--gpus 2 --batch-size 16 --workers 8` to pretraining. On 1, 2, or 4 GPUs, the same four groups of four pairs define the InfoNCE negatives. With `--gpus 1`, all 16 pairs must fit in memory.

Each keyframe pairs with a sweep five frames away. PPM uses a one-sided 11-sweep window, not the centered window in the supplement. Motion correction applies only to image projection.

## Evaluate on nuScenes

Evaluate the final downstream checkpoints on one GPU.

```bash
python experiments/evaluate.py --slidr ../SLidR --root /data/nuscenes \
  --weights runs/linear/model.pt --output runs/linear/metrics.json
python experiments/evaluate.py --slidr ../SLidR --root /data/nuscenes \
  --weights runs/finetune/model.pt --output runs/finetune/metrics.json
```

Report `val_miou_percent` over 16 classes and 6,019 validation keyframes. `difference_pp` is the difference from the paper in percentage points.

## Attribution

Based on [SLidR](https://github.com/valeoai/SLidR) (Sautier et al., CVPR 2022). See [LICENSE-SLidR](LICENSE-SLidR).
