# The Devil is in the Details: Simple Remedies for Image-to-LiDAR Representation Learning

Wonjun Jo, Kwon Byung-Ki, Kim Ji-Yeon, Hawook Jeong, Kyungdon Joo, and Tae-Hyun Oh

*Asian Conference on Computer Vision (ACCV)*, 2024.

[Paper](https://openaccess.thecvf.com/content/ACCV2024/html/Jo_The_Devil_is_in_the_Details_Simple_Remedies_for__ACCV_2024_paper.html) · [Project Page](https://sr-i2l.github.io/) · [arXiv](https://arxiv.org/abs/2501.09485)

We improve image-to-LiDAR representation learning by reducing spatial quantization errors and using LiDAR sweeps captured between camera frames.

## Getting started

1. [Prepare nuScenes](preprocessing/README.md) with the pinned Patchwork++ build, PPM and SLIC.
2. [Train MinkUNet with MoCo v2](experiments/README.md) using [CUDA 11.1](experiments/README.md#cuda-111) or [CUDA 12.8 for Blackwell](experiments/blackwell/README.md).
3. [Evaluate the final checkpoints](experiments/README.md#evaluate-on-nuscenes) on nuScenes lidarseg.

[Minimal PyTorch example](example.py) · [Paired-sweep distillation](i2l_remedy.py)

The [PPM cache](preprocessing/README.md#what-is-stored) stores one transform per moving cluster, reducing storage by **98.35%** on 1,449 pairs. The full training cache occupies **431 MB**.

## Paper results

### 3D semantic segmentation on nuScenes

| Protocol | Labels | mIoU (%) ↑ |
| --- | ---: | ---: |
| Linear probing | 100% | 45.2 |
| Fine-tuning | 1% | 42.7 |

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
