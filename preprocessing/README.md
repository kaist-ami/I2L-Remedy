# Prepare the ACCV paired sweeps

Use [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) with the metadata, maps, six camera images per keyframe, `samples/LIDAR_TOP` **and** `sweeps/LIDAR_TOP`. Keyframes alone cannot reproduce the five-sweep offset. Use a writable dataset root or a private directory with links to the original folders. The downstream segmentation experiments also require lidarseg.

## Run from the repository root

Use Linux x86-64 with a C/C++ compiler and the OpenGL runtime needed by Open3D and OpenCV. The [Conda recipe](environment.yml) uses the public [Patchwork++ binding](https://pypi.org/project/pypatchworkpp/1.4.1/) in place of the archived local build. Its NumPy requirement differs from the training stack, so preprocessing has [separate dependencies](requirements.txt). Build HDBSCAN after NumPy and Cython are installed.

```bash
conda env create -f preprocessing/environment.yml
conda activate i2l-prepare
python -m pip install --no-build-isolation --no-deps hdbscan==0.8.29
python -m pip check
python preprocessing/check.py
python preprocessing/benchmark.py

# First scene only, then resume the full run.
export DATA=/path/to/nuscenes
OMP_NUM_THREADS=1 python preprocessing/prepare.py --root "$DATA" --start 0 --stop 1
OMP_NUM_THREADS=1 python preprocessing/prepare.py --root "$DATA"
```

Scene ranges are zero-based and half-open. Split the workload into **disjoint** ranges if needed. Each process loads the nuScenes metadata; check memory before increasing concurrency. Use `--mode motion` or `--mode slic` to run one part. Writes are atomic and existing files are skipped. Use a new cache root if you change preprocessing parameters.

## What is stored

- `ppm_v1/<lidar-token>.npz`: one archive per keyframe. It contains the sweep metadata, ordered labels for the two scans (uint16), and one float64 row per non-identity moving cluster: `label, qw, qx, qy, qz, tx, ty, tz`. The loader applies these transforms in global coordinates for matching only. No per-point quaternion lists, dense transformed clouds or pickle objects are stored.
- `superpixels/superpixels_slic/<camera-token>.png`: single-channel SLIC masks (150 target regions, compactness 6, sigma 3).
- The [training loader](../experiments/pairing.py) prefers the new archives. It also supports trusted original `chunk_tokens_0_5_10sweeps_v2/` and `chunk_labels_0_5_compressed_10sweeps_v2/` pickles if the corresponding archive is absent. Do not load third-party pickles.

## Recipe and checks

The original scripts use an 11-sweep window ending at the keyframe, or starting there near the beginning of a scene. The paired sweep is the middle one. We prevent negative indexing at the start of a scene. Patchwork++ removes ground and points within 3 m are marked as ego. HDBSCAN keeps up to 300 clusters (minimum size 50); an x or y centroid range above 0.5 m marks motion. We chain point-to-point ICP toward the keyframe only for the consumed sweep (0.5 m correspondence limit, 50 iterations per fit). We omit unused registrations, debug exports and per-point duplicate transforms. Oversized cluster IDs are remapped to avoid colliding with the moving-label range.

`check.py` exercises clustering, SLIC and both motion directions on synthetic inputs. `benchmark.py` compares serialized bytes for two 32,000-point scans against the original pickle layout and checks labels and corrected coordinates. These are synthetic checks, **not** an estimate of total dataset size or a training result.

Next: [train with SLidR](../experiments/README.md).
