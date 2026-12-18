# Prepare nuScenes

Use [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) with metadata, maps, six cameras, LiDAR keyframes, `sweeps/LIDAR_TOP/` and lidarseg. If `panoptic.json` is present, include its labels too.

## Setup and processing

Run from the repository root on Linux x86-64 with Conda, Git, a C++14 compiler and OpenGL. Use the pinned Patchwork++ and Eigen sources below; other builds can change ground masks.

```bash
conda env create -f preprocessing/environment.yml
conda activate i2l-prepare
python -m pip install --no-cache-dir --no-build-isolation --no-deps --no-binary=hdbscan hdbscan==0.8.29
python -m pip check
git clone https://github.com/url-kaist/patchwork-plusplus.git ../patchwork-plusplus
git -C ../patchwork-plusplus switch --detach 12c08f7d37bf828fb451a735879cb22e3e9f112d
git clone --depth 1 --branch 3.3.4 https://github.com/eigenteam/eigen-git-mirror.git ../eigen-3.3.4
python preprocessing/build_patchwork.py ../patchwork-plusplus ../eigen-3.3.4
python preprocessing/check.py
python preprocessing/check_cache.py

export DATA=/data/nuscenes
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python preprocessing/prepare.py --root "$DATA" --first-pair
python preprocessing/prepare.py --root "$DATA"
```

- `--mode motion` or `--mode slic` runs one stage. The default runs both. SLIC defaults to `NUMPY_MADVISE_HUGEPAGE=0` on Linux.
- `--start` and `--stop` select a zero-based, half-open scene range. Existing outputs are skipped. Use a fresh directory if settings change.

## Expected outputs

| 700 training scenes | Files |
| --- | ---: |
| `ppm_v1/<lidar-token>.npz` | 28,130 |
| `superpixels/superpixels_slic/<camera-token>.png` | 168,780 |

Next: [Train and evaluate](../experiments/README.md).
