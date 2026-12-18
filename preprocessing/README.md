# Prepare the ACCV paired sweeps

Use [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) with the metadata, maps, six camera images per keyframe, `samples/LIDAR_TOP` **and** `sweeps/LIDAR_TOP`. Keyframes alone cannot reproduce the five-sweep offset. Use a writable dataset root or a private directory with links to the original folders. The downstream segmentation experiments also require lidarseg.

If the metadata contains `panoptic.json` or `lidarseg.json`, the nuScenes devkit also checks the corresponding `panoptic/v1.0-trainval/` or `lidarseg/v1.0-trainval/` directory. Link it when building a separate data root. PPM itself does not use panoptic labels.

## Run from the repository root

Use Linux x86-64 with Git, a C++14 compiler and the OpenGL runtime needed by Open3D and OpenCV. Keep this [Conda environment](environment.yml) separate from training. Build HDBSCAN against the pinned NumPy version and the local Patchwork++ binding against Eigen 3.3.4.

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
python preprocessing/benchmark.py

# Check one keyframe and its paired sweep before processing all 700 scenes.
export DATA=/path/to/nuscenes
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python preprocessing/prepare.py --root "$DATA" --first-pair
python preprocessing/prepare.py --root "$DATA"
```

**Upgrading:** the PyPI `pypatchworkpp==1.4.1` wheel and other Eigen versions can change ground masks and subsequent motion estimates. If you used the wheel, regenerate PPM in a fresh data root with the pinned sources above. Existing files are skipped, not upgraded. SLIC is independent of Patchwork++.

The default `--split train` selects the 700 official training scenes in metadata order, including SLidR's 100 verification scenes. Expect 28,130 PPM archives and 168,780 SLIC masks. Table 3 does not require these caches for the 150 validation scenes. Use `--split all` only to process all 850 trainval scenes, including validation sweeps and images.

`--start` and `--stop` index the **selected split** after filtering. Ranges are zero-based and half-open: `--start 0 --stop 350` and `--start 350 --stop 700` partition the training scenes. Use `--split all` to retain the previous raw trainval indexing when resuming old ranges.

Each process loads the nuScenes metadata; check memory before increasing concurrency. Use `--mode motion` or `--mode slic` to run one part. Writes are atomic and existing files are skipped. Use a new cache root if you change preprocessing parameters.

## What is stored

- `ppm_v1/<lidar-token>.npz`: one archive per keyframe. It contains the sweep metadata, ordered labels for the two scans (uint16), and one float64 row per non-identity moving cluster: `label, qw, qx, qy, qz, tx, ty, tz`. The loader applies these transforms in global coordinates for matching only. No per-point quaternion lists, dense transformed clouds or pickle objects are stored.
- `superpixels/superpixels_slic/<camera-token>.png`: single-channel SLIC masks (150 target regions, compactness 6, sigma 3).
- The [training loader](../experiments/pairing.py) prefers the new archives. It also supports trusted original `chunk_tokens_0_5_10sweeps_v2/` and `chunk_labels_0_5_compressed_10sweeps_v2/` pickles if the corresponding archive is absent. Do not load third-party pickles.

## Recipe and checks

The original scripts use an 11-sweep window ending at the keyframe, or starting there near the beginning of a scene. The paired sweep is the middle one. We prevent negative indexing at the start of a scene. Patchwork++ removes ground and points within 3 m are marked as ego. HDBSCAN keeps up to 300 clusters (minimum size 50); an x or y centroid range above 0.5 m marks motion. We chain point-to-point ICP toward the keyframe only for the consumed sweep (0.5 m correspondence limit, 50 iterations per fit). We omit unused registrations, debug exports and per-point duplicate transforms. Oversized cluster IDs are remapped to avoid colliding with the moving-label range.

`check.py` exercises clustering, SLIC and both motion directions on synthetic inputs. `benchmark.py` compares serialized bytes for two 32,000-point scans against the original pickle layout and checks labels and corrected coordinates. These are synthetic checks, **not** an estimate of total dataset size or a training result.

Next: [train with SLidR](../experiments/README.md).
