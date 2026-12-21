# Prepare nuScenes

Run from the repository root. Use Linux x86-64, Conda, Git, a C++14 compiler and OpenGL.
`bash setup.sh prepare` builds the pinned Patchwork++ binding with Eigen 3.3.4 and checks PPM and SLIC. Run it once; other builds can change ground masks.

Place or link [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) at `data/nuscenes` or set `DATA` to its writable root. Include metadata, maps, camera and LiDAR keyframes, `sweeps/LIDAR_TOP/` and lidarseg. If `panoptic.json` is present, include its labels too.

```bash
conda activate i2l-prepare
export DATA="${DATA:-./data/nuscenes}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python preprocessing/prepare.py --root "$DATA" --first-pair
python preprocessing/prepare.py --root "$DATA"
python preprocessing/check_cache.py --root "$DATA"  # optional full cache check
```

| Output for 700 training scenes | Files |
| --- | ---: |
| `ppm_v1/<lidar-token>.npz` | 28,130 |
| `superpixels/superpixels_slic/<camera-token>.png` | 168,780 |

Use `--mode motion` or `--mode slic` for one stage. Split work by scene with `--start` (inclusive) and `--stop` (exclusive). Rerun to skip completed files. If settings change, use a fresh cache.

Next: [Pretraining and segmentation](../experiments/README.md).
