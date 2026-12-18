# nuScenes training and segmentation

This directory adapts the ACCV research code for the **MinkUNet + MoCo v2** experiments. It contains the paired-sweep dataset, augmentations, sparse superpixel pooling, Lightning training loop and three stage configurations. We use an unmodified [SLidR checkout](https://github.com/valeoai/SLidR/tree/7e47b91fd52f5b473650baeff7725b87a6f4f2c1) for the backbones, contrastive criterion, downstream training and segmentation metrics. The launcher checks the commit and imports it directly.

## Environment

For an RTX PRO 6000 Blackwell, follow the [CUDA 12.8 build](blackwell/README.md) instead. Both setups require the same SLidR checkout. Do not mix their Python or CUDA packages.

```bash
git clone https://github.com/valeoai/SLidR.git ../SLidR
git -C ../SLidR switch --detach 7e47b91fd52f5b473650baeff7725b87a6f4f2c1
```

### CUDA 11.1

From the repository root on Linux x86-64, use a CUDA 11.1-compatible GPU, the matching CUDA toolkit (`nvcc` on PATH), its runtime libraries, and a compatible C++ compiler. The original CUDA 11.1 binaries do not target Blackwell. This [Conda recipe](environment.yml) loads [the pinned training dependencies](requirements.txt); build MinkowskiEngine **after** PyTorch is installed, with the GPU visible.

```bash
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

Keep the pinned pip version for these legacy [build options](https://github.com/NVIDIA/MinkowskiEngine). The recipe uses the same core versions as the CPU checks (Python 3.8.16, PyTorch 1.8.1+cu111, torchvision 0.9.1+cu111, MinkowskiEngine 0.5.4 and Lightning 1.5.0). It is not a complete system image.

## Inputs and checks

The commands below use CUDA 11.1. On Blackwell, keep `i2l-cu128` active and use `bash experiments/blackwell/python.sh` in place of `python` for checks, training and evaluation.

1. Prepare nuScenes v1.0-trainval with all camera images, LiDAR keyframes and sweeps. Install lidarseg annotations for the downstream stages. Here `/data/nuscenes` contains the metadata directory `v1.0-trainval/`.
2. Generate the [PPM and SLIC caches](../preprocessing/README.md) with `i2l-prepare`. The default pretraining and verification splits together use all 700 official training scenes. Pretraining reads `ppm_v1/<lidar-token>.npz` and `superpixels/superpixels_slic/<camera-token>.png`. Legacy PPM files are supported for trusted local datasets.
3. Download the [MoCo v2 ResNet-50 800-epoch checkpoint](https://dl.fbaipublicfiles.com/moco/moco_checkpoints/moco_v2_800ep/moco_v2_800ep_pretrain.pth.tar) from the original authors and place it at `weights/moco_v2.pt` relative to your launch directory. Do not unpack the state dict. Only load trusted checkpoints and self-generated pickle files.

```bash
conda activate i2l-train
python experiments/check.py --slidr ../SLidR
python experiments/check.py --slidr ../SLidR --backbones
python experiments/check.py --slidr ../SLidR --root /data/nuscenes
python experiments/run.py pretrain --slidr ../SLidR --root /data/nuscenes \
  --output runs/smoke --gpus 1 --batch-size 1 --workers 0 --smoke
```

`check.py` uses synthetic data on CPU. Its default mode needs only PyTorch, NumPy, PyYAML, pyquaternion and the SLidR checkout. It tests cache loading, motion transforms, batch offsets, superpixel pooling, InfoNCE backward and point-level mIoU. Add `--backbones` with the training stack and MoCo weights to check finite, nonzero gradients through the real sparse encoder and image decoder. Neither CPU check needs nuScenes. `--smoke` instead runs one real training and validation batch on CUDA and does not save a checkpoint.

Use `--root` after preparing the first training scene to test voxelization and pixel correspondences on an actual keyframe and its paired sweep. This CPU check needs the training stack; it does not run or score a training epoch.

## Run

Both Table 3 experiments start from the same pretrained model. Do not initialize fine-tuning from the linear probe.

```bash
python experiments/run.py pretrain --slidr ../SLidR --root /data/nuscenes \
  --output runs/pretrain
python experiments/run.py linear --slidr ../SLidR --root /data/nuscenes \
  --weights runs/pretrain/model.pt --output runs/linear
python experiments/run.py finetune --slidr ../SLidR --root /data/nuscenes \
  --weights runs/pretrain/model.pt --output runs/finetune
```

Each downstream run evaluates nuScenes validation mIoU every epoch on one GPU and saves the final model. Each stage writes a resolved `config.yaml` and `model.pt` to its output directory. Pretraining also saves `<epoch>_model.pt` every ten epochs. Use a new output directory per run. Checkpoints contain weights and configuration, not optimizer state for resuming training.

| Stage | Default settings |
| --- | --- |
| [Pretrain](configs/pretrain.yaml) | SLidR 600/100 train/verification split, 50 epochs, 4 GPUs, SGD 0.5 with cosine schedule, temperature 0.07. Global batch 16 keyframes, each with one sweep, i.e. 32 point clouds. |
| [Linear](configs/linear.yaml) | Frozen trunk; 50 epochs, learning rate 0.05, full training split. |
| [Fine-tune](configs/finetune.yaml) | Every 100th training scene (1% protocol); 100 epochs, learning rates 0.02 for trunk and 2.0 for head. |

For two GPUs, append `--gpus 2 --batch-size 16 --workers 8` to the pretraining command. This keeps the global batch at 16 but changes the per-device batch from 4 to 8. Negatives are local to each GPU, so this is not identical to the four-GPU setup.

Override hardware with `CUDA_VISIBLE_DEVICES`, `--gpus`, `--workers` and `--batch-size`. The global batch must be divisible by the GPU count. `--epochs` overrides the schedule duration. Use `--cfg` for a complete replacement stage YAML.

## Evaluate Table 3

To re-evaluate without training, use the final **downstream** checkpoints in the training environment. Only the nuScenes validation LiDAR keyframes, metadata and lidarseg labels are needed at this step. Use one GPU and trusted checkpoints only.

```bash
python experiments/evaluate.py --slidr ../SLidR --root /data/nuscenes \
  --weights runs/linear/model.pt --output runs/linear/metrics.json
python experiments/evaluate.py --slidr ../SLidR --root /data/nuscenes \
  --weights runs/finetune/model.pt --output runs/finetune/metrics.json
```

[evaluate.py](evaluate.py) identifies the protocol from the saved configuration, checks the schedule and label fraction, and loads the entire segmentation model strictly. It maps voxel predictions back to raw points, suppresses class 0 as in training validation, and pools the confusion matrices across all 6,019 validation keyframes before averaging IoU over the 16 scored classes.

Compare the final epoch, not the best validation epoch. `val_miou_percent` is the primary score. `difference_pp` subtracts the paper value (45.2 for linear probing, 42.7 for fine-tuning). `diagnostic_allow_void` reports mIoU (%) if class 0 can be predicted, as in standalone SLidR; it is not a replacement for the primary score. Older SLidR files do not record the epoch (`checkpoint_epoch: null`), so verify the final epoch in the training log. Omit `--output` to print the results without writing a file.

## What this version implements

- Each keyframe is paired with a sweep five LiDAR frames away. Motion estimation uses a one-sided 11-sweep window, not the centered window illustrated in the supplement. Cached transforms apply in global coordinates only for image projection. Raw point clouds are independently augmented and voxelized in Cartesian coordinates at 5 cm.
- `transforms_ours.py` keeps labels, pixels and point IDs together through cuboid removal, cropping and mirroring. `pooling.py` excludes ego matches, averages point and image features **after** the backbones have normalized them, and retains the original nonempty-region test. Queries are 3D, keys are 2D (supplementary Algorithm 1); there is no second normalization after averaging.
- Training restores rotation and axis flips from the original config. The loader checks cache alignment and limits crop retries. This recipe does not reproduce every historical configuration. Full CUDA training and benchmark scores remain unverified. KITTI detection, alternate teachers, ablations and pretrained weights are not included.

## Attribution

The original experiments extend SLidR by Sautier et al., CVPR 2022. Modified SLidR-derived files retain attribution; see [LICENSE-SLidR](LICENSE-SLidR). The external checkout, datasets and model weights remain subject to their respective terms.
