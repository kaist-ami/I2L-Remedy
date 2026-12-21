# nuScenes training and segmentation

## Setup

Run from the repository root after [preparing nuScenes](../preprocessing/README.md).
The [installer](../setup.sh) pins [SLidR](https://github.com/valeoai/SLidR/tree/7e47b91fd52f5b473650baeff7725b87a6f4f2c1) under `third_party/SLidR`.

| Platform | Install once | Activate |
| --- | --- | --- |
| [Blackwell · CUDA 12.8](blackwell/README.md) | Set `CUDA_HOME`, then `bash setup.sh blackwell` | `conda activate i2l-cu128` |
| CUDA 11.1 toolkit and compatible C++ compiler | `bash setup.sh cuda111` | `conda activate i2l-train` |

Save the [MoCo v2 ResNet-50 checkpoint](https://dl.fbaipublicfiles.com/moco/moco_checkpoints/moco_v2_800ep/moco_v2_800ep_pretrain.pth.tar) as `weights/moco_v2.pt`. Use trusted weights only.

```bash
export DATA="${DATA:-./data/nuscenes}"
run=(python)
if [[ "$CONDA_DEFAULT_ENV" == i2l-cu128 ]]; then run=(bash experiments/blackwell/python.sh); fi
"${run[@]}" experiments/check.py --root "$DATA" --backbones
```

## Pretrain

Use the same Bash session. For a one-batch check, add `--smoke` and choose a separate output directory. Data and output paths are not stored in `config.yaml` or `model.pt`.

```bash
"${run[@]}" experiments/run.py pretrain --root "$DATA" --output runs/pretrain \
  --gpus 2 --batch-size 16 --workers 8
```

[Pretraining](configs/pretrain.yaml) runs for 50 epochs on 600 scenes with 100 verification scenes. The default is four GPUs. On 1, 2 or 4 GPUs, a global batch of 16 uses the same four independent InfoNCE groups of four pairs. With one GPU, all 16 pairs must fit in memory.

Each keyframe pairs with a sweep five frames away. The training code places the keyframe at one end of the 11-scan PPM window, not the center as in the supplement. A cluster is moving if its centroid spans more than 0.5 m along either horizontal axis. Only image projection uses the correction.

## Segmentation

On one GPU, train both heads independently from the same final pretrained weights.
[Linear probing](configs/linear.yaml) uses all labels for 50 epochs; [fine-tuning](configs/finetune.yaml) uses every 100th training scene for 100 epochs.

```bash
for task in linear finetune; do
  "${run[@]}" experiments/run.py "$task" --root "$DATA" \
    --weights runs/pretrain/model.pt --output "runs/$task"
done
```

## Evaluate on nuScenes

```bash
for task in linear finetune; do
  "${run[@]}" experiments/evaluate.py --root "$DATA" \
    --weights "runs/$task/model.pt" --output "runs/$task/metrics.json"
done
```

Report `val_miou_percent` over 16 classes and 6,019 validation keyframes. `difference_pp` is the difference from the paper in percentage points.

## Attribution

Based on [SLidR](https://github.com/valeoai/SLidR) (Sautier et al., CVPR 2022). See [LICENSE-SLidR](LICENSE-SLidR).
