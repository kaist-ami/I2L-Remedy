# The Devil is in the Details: Simple Remedies for Image-to-LiDAR Representation Learning

Wonjun Jo, Kwon Byung-Ki, Kim Ji-Yeon, Hawook Jeong, Kyungdon Joo, and Tae-Hyun Oh

*Asian Conference on Computer Vision (ACCV)*, 2024.

[Paper](https://openaccess.thecvf.com/content/ACCV2024/html/Jo_The_Devil_is_in_the_Details_Simple_Remedies_for__ACCV_2024_paper.html) · [Project Page](https://sr-i2l.github.io/) · [arXiv](https://arxiv.org/abs/2501.09485)

We improve image-to-LiDAR representation learning by reducing spatial quantization errors and using LiDAR sweeps captured between camera frames.

## Getting started

Use Linux, Conda and [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) with LiDAR sweeps and lidarseg.

```bash
git clone https://github.com/kaist-ami/I2L-Remedy.git
cd I2L-Remedy
bash setup.sh prepare
```

1. [Prepare the PPM and SLIC caches](preprocessing/README.md).
2. [Install the training environment](experiments/README.md#setup) for CUDA 11.1 or [Blackwell / CUDA 12.8](experiments/blackwell/README.md).
3. [Pretrain on 1, 2 or 4 GPUs](experiments/README.md#pretrain), then [train and evaluate the segmentation heads](experiments/README.md#segmentation).

## Paper results: nuScenes 3D semantic segmentation

| Protocol | Labels | mIoU (%) ↑ |
| --- | ---: | ---: |
| Linear probing | 100% | 45.2 |
| Fine-tuning | 1% | 42.7 |

## Citation

[ACCV 2024](https://doi.org/10.1007/978-981-96-0969-7_2)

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
