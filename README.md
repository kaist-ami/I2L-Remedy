# The Devil is in the Details: Simple Remedies for Image-to-LiDAR Representation Learning [ACCV'24]

Authors: Wonjun Jo, Kwon Byung-Ki, Kim Ji-Yeon, Hawook Jeong, Kyungdon Joo, and Tae-Hyun Oh

[Project](https://sr-i2l.github.io/) | [Paper](https://openaccess.thecvf.com/content/ACCV2024/html/Jo_The_Devil_is_in_the_Details_Simple_Remedies_for__ACCV_2024_paper.html) | [arXiv](https://arxiv.org/abs/2501.09485)

We improve image-to-LiDAR representation learning by reducing spatial quantization errors and using LiDAR sweeps captured between camera frames.

## Reproduce the experiments

1. [Prepare nuScenes](preprocessing/README.md). Build compact PPM motion caches and SLIC maps. You need both keyframes and intermediate LiDAR sweeps.
2. [Train and evaluate](experiments/README.md). Run paired-sweep pretraining with MinkUNet and MoCo v2, then linear probing or 1% fine-tuning on nuScenes lidarseg.

These recipes are adapted from our SLidR experiments. The guides describe the recovered settings, changes and checks. Datasets and weights are not bundled, and we have not independently reproduced the reported scores with this release.

## Minimal example

[i2l_remedy.py](i2l_remedy.py) contains a standalone PyTorch implementation of three steps from our [SLidR](https://github.com/valeoai/SLidR)-based experiments:

1. Quantize each sweep into 5 cm Cartesian voxels and map raw point IDs to voxel IDs.
2. Project points into the keyframe camera. Apply precomputed object motion in world coordinates for matching only.
3. Pool normalized voxel and pixel features by superpixel and compute InfoNCE with 3D queries and 2D keys.

Run the [CPU example](example.py) with synthetic data:

```bash
python -m pip install "torch>=2.0"
python example.py
```

This example illustrates the objective only. The experiment code uses the actual paired data loader, SLidR backbones and training pipeline.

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
