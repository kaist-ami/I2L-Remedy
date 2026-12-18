# The Devil is in the Details: Simple Remedies for Image-to-LiDAR Representation Learning [ACCV'24]

Authors: Wonjun Jo, Kwon Byung-Ki, Kim Ji-Yeon, Hawook Jeong, Kyungdon Joo, and Tae-Hyun Oh

[Project](https://sr-i2l.github.io/) | [Paper](https://openaccess.thecvf.com/content/ACCV2024/html/Jo_The_Devil_is_in_the_Details_Simple_Remedies_for__ACCV_2024_paper.html) | [arXiv](https://arxiv.org/abs/2501.09485)

We improve image-to-LiDAR representation learning by reducing spatial quantization errors and using LiDAR sweeps captured between camera frames.

## nuScenes 3D semantic segmentation · Table 3

The **Ours** row uses a single pretraining checkpoint for two independent downstream runs.

| Protocol | Labels | Paper mIoU (%) |
| --- | ---: | ---: |
| Linear probing | 100% | 45.2 |
| Fine-tuning | 1% | 42.7 |

These are published reference scores, not results measured with this release.

Use two Linux x86-64 Conda environments. Run each guide from the repository root **including its native build step**:

1. [Prepare nuScenes](preprocessing/README.md) with [i2l-prepare](preprocessing/environment.yml). Build the pinned Patchwork++ binding, then generate PPM motion caches and SLIC maps. If you previously used the PyPI wheel, regenerate PPM in a fresh directory.
2. [Train](experiments/README.md#run) with the [CUDA 11.1 environment](experiments/environment.yml) or the [CUDA 12.8 setup for Blackwell](experiments/blackwell/README.md). Pretrain MinkUNet with MoCo v2, then fit the linear probe and fine-tune a separate copy of the encoder.
3. [Evaluate the final checkpoints](experiments/README.md#evaluate-table-3) on nuScenes lidarseg. The [evaluation script](experiments/evaluate.py) reports validation mIoU and the difference from Table 3 in percentage points.

**PPM cache size.** We [store each motion transform once per cluster](preprocessing/README.md#what-is-stored) instead of repeating it for every point. For 1,449 nuScenes training pairs, compressed NPZ files used 22.35 MB versus 1,356.79 MB for the same data reserialized in the original pickle format (**98.35% less**). The full PPM cache for all 28,130 training pairs is **431 MB**.

The CPU checks cover preprocessing, the SLidR backbones and evaluation metrics. They do not establish end-to-end GPU results. Data and weights are not included.

## Minimal example

[i2l_remedy.py](i2l_remedy.py) contains a standalone PyTorch implementation of three steps from our [SLidR](https://github.com/valeoai/SLidR)-based experiments:

1. Quantize each sweep into 5 cm Cartesian voxels and map raw point IDs to voxel IDs.
2. Project points into the keyframe camera. Apply precomputed object motion in world coordinates for matching only.
3. Pool normalized voxel and pixel features by superpixel and compute InfoNCE with 3D queries and 2D keys.

Run the [CPU example](example.py) with synthetic data in a separate Python environment. Do not upgrade PyTorch in `i2l-train`.

```bash
python -m pip install "torch>=2.0"
python example.py
```

## Citation

Please cite the [published ACCV 2024 paper](https://doi.org/10.1007/978-981-96-0969-7_2):

```bibtex
@inproceedings{jo2025devil,
  author    = {Jo, Wonjun and Byung-Ki, Kwon and Ji-Yeon, Kim and Jeong, Hawook and Joo, Kyungdon and Oh, Tae-Hyun},
  title     = {The Devil Is in the Details: Simple Remedies for Image-to-{LiDAR} Representation Learning},
  booktitle = {Computer Vision -- {ACCV} 2024},
  series    = {Lecture Notes in Computer Science},
  volume    = {15480},
  year      = {2025},
  publisher = {Springer Nature Singapore},
  pages     = {20--37},
  doi       = {10.1007/978-981-96-0969-7_2}
}
```
