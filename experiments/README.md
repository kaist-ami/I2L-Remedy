# nuScenes training and segmentation

This directory adapts the ACCV research code for the **MinkUNet + MoCo v2** experiments. It contains the paired-sweep dataset, augmentations, sparse superpixel pooling, Lightning training loop and three stage configurations. We use an unmodified [SLidR checkout](https://github.com/valeoai/SLidR/tree/7e47b91fd52f5b473650baeff7725b87a6f4f2c1) for the backbones, contrastive criterion, downstream training and segmentation metrics. The launcher checks the commit and imports it directly.

## Environment

From the repository root on Linux x86-64, use a CUDA 11.1-compatible GPU, the matching CUDA toolkit (`nvcc` on PATH), its runtime libraries, and a compatible C++ compiler. The original CUDA 11.1 binaries do not target Blackwell. This [Conda recipe](environment.yml) loads [the pinned training dependencies](requirements.txt); build MinkowskiEngine **after** PyTorch is installed, with the GPU visible.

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

Keep the environment's pip version for these legacy [build options](https://github.com/NVIDIA/MinkowskiEngine). The archived CPU check used Python 3.8.16, PyTorch 1.8.1+cu111, torchvision 0.9.1+cu111, MinkowskiEngine 0.5.4 and Lightning 1.5.0. The recipe preserves these versions but is not an exact machine image.

## Inputs and checks

1. Prepare nuScenes v1.0-trainval with all camera images, LiDAR keyframes and sweeps. Install lidarseg annotations for the downstream stages. Here `/data/nuscenes` contains the metadata directory `v1.0-trainval/`.
2. Generate the [PPM and SLIC caches](../preprocessing/README.md) with `i2l-prepare`. The default pretraining and verification splits together use all 700 official training scenes. Pretraining reads `ppm_v1/<lidar-token>.npz` and `superpixels/superpixels_slic/<camera-token>.png`. Legacy PPM files are supported for trusted local datasets.
3. Download the [MoCo v2 ResNet-50 800-epoch checkpoint](https://dl.fbaipublicfiles.com/moco/moco_checkpoints/moco_v2_800ep/moco_v2_800ep_pretrain.pth.tar) from the original authors and place it at `weights/moco_v2.pt` relative to your launch directory. Do not unpack the state dict. Only load trusted checkpoints and self-generated pickle files.

```bash
conda activate i2l-train
python experiments/check.py --slidr ../SLidR
python experiments/check.py --slidr ../SLidR --backbones
python experiments/run.py pretrain --slidr ../SLidR --root /data/nuscenes \
  --output runs/smoke --gpus 1 --batch-size 1 --workers 0 --smoke
```

`check.py` uses synthetic data on CPU. Its default mode needs only PyTorch, NumPy, PyYAML, pyquaternion and the SLidR checkout. It tests cache loading, motion transforms, batch offsets, superpixel pooling and backpropagation through InfoNCE. Add `--backbones` with the training stack and MoCo weights to check finite, nonzero gradients through the real sparse encoder and image decoder. Neither CPU check needs nuScenes. `--smoke` instead runs one real training and validation batch on CUDA and does not save a checkpoint.

## Run

```bash
python experiments/run.py pretrain --slidr ../SLidR --root /data/nuscenes \
  --output runs/pretrain
python experiments/run.py linear --slidr ../SLidR --root /data/nuscenes \
  --weights runs/pretrain/model.pt --output runs/linear
python experiments/run.py finetune --slidr ../SLidR --root /data/nuscenes \
  --weights runs/pretrain/model.pt --output runs/finetune
```

The last two commands are independent. Both evaluate nuScenes validation mIoU every epoch on one GPU, ignoring class 0, and save the final model. Each stage writes a resolved `config.yaml` and `model.pt` to its output directory. Pretraining also saves `<epoch>_model.pt` every ten epochs. Use a new output directory per run. Checkpoints contain weights and configuration, not optimizer state for resuming training.

| Stage | Default settings |
| --- | --- |
| [Pretrain](configs/pretrain.yaml) | SLidR 600/100 train/verification split, 50 epochs, 4 GPUs, SGD 0.5 with cosine schedule, temperature 0.07. Global batch 16 keyframes, each with one sweep, i.e. 32 point clouds. |
| [Linear](configs/linear.yaml) | Frozen trunk; 50 epochs, learning rate 0.05, full training split. |
| [Fine-tune](configs/finetune.yaml) | Every 100th training scene (1% protocol); 100 epochs, learning rates 0.02 for trunk and 2.0 for head. |

Override hardware with `CUDA_VISIBLE_DEVICES`, `--gpus`, `--workers` and `--batch-size`. The global batch must be divisible by the GPU count. Negatives are local to each GPU; changing the per-device batch changes training. `--epochs` overrides the schedule duration. Use `--cfg` for a complete replacement stage YAML.

## What this version implements

- The recovered fixed-gap variant uses a keyframe and a sweep five LiDAR frames away. It uses a one-sided 11-sweep window for motion estimation, not the centered-window illustration in the supplement. Cached transforms apply in global coordinates only for image projection. Raw point clouds are independently augmented and voxelized in Cartesian coordinates at 5 cm.
- `transforms_ours.py` keeps labels, pixels and point IDs together through cuboid removal, cropping and mirroring. `pooling.py` excludes ego matches, averages point and image features **after** the backbones have normalized them, and retains the original nonempty-region test. Queries are 3D, keys are 2D (supplementary Algorithm 1); there is no second normalization after averaging.
- The release restores rotation and axis flips selected by the training config but disabled in the visualization snapshot. It removes per-step visualization exports, hard-coded paths and experiment tracking, checks cache alignment, and bounds the crop retry loop. It omits unused research branches. These sources are not a bit-exact snapshot of every reported run. No full CUDA training or benchmark reproduction was performed for this release. KITTI detection, alternate teachers, ablations and pretrained weights are not included.

## Attribution

The original experiments extend SLidR by Sautier et al., CVPR 2022. Modified SLidR-derived files retain attribution; see [LICENSE-SLidR](LICENSE-SLidR). The external checkout, datasets and model weights remain subject to their respective terms.
