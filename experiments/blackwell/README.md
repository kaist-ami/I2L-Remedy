# RTX PRO 6000 Blackwell · CUDA 12.8

Use this **instead of** the CUDA 11.1 training environment on SM 120 GPUs.
It keeps the [training configs](../configs/) and [preprocessing](../../preprocessing/README.md)
unchanged. This is a compatibility build, not the original paper environment.

## Build

Run from the repository root on Linux x86-64, in a path without spaces.
Install a compatible NVIDIA driver, the **full** CUDA 12.8 toolkit
(including nvcc, cuSPARSE and development headers), GCC/G++ 13, OpenBLAS
development files, GNU patch and Conda. The PyTorch wheels alone do not
provide the compiler. Use a fresh SLidR checkout or reuse the pinned one.

```bash
git clone https://github.com/valeoai/SLidR.git ../SLidR
git -C ../SLidR switch --detach 7e47b91fd52f5b473650baeff7725b87a6f4f2c1
conda env create -f experiments/blackwell/environment.yml
conda activate i2l-cu128
export CUDA_HOME=/usr/local/cuda-12.8
bash experiments/blackwell/build.sh
```

The build hides all GPUs, uses up to four compilation jobs (override
`MAX_JOBS` if needed) and requires a new `runs/blackwell` directory.
It checks the upstream revision and wheel hash before applying patches.
If a build fails, inspect and move aside its directory before retrying.

## Check and run

Follow [Inputs and checks](../README.md#inputs-and-checks) for nuScenes,
PPM, SLIC and the MoCo v2 weights. Stay in `i2l-cu128`. Use the launcher
below in place of `python` for **all** training and evaluation commands.
It loads the local build and compatibility hooks only for that process
and its children.

```bash
CUDA_VISIBLE_DEVICES="" bash experiments/blackwell/python.sh experiments/check.py \
  --slidr ../SLidR --backbones

# Select a free GPU and a fresh output directory for one real batch.
CUDA_VISIBLE_DEVICES=0 bash experiments/blackwell/python.sh experiments/run.py pretrain \
  --slidr ../SLidR --root /data/nuscenes --output runs/smoke-cu128 \
  --gpus 1 --batch-size 1 --workers 0 --smoke
```

Only after the smoke check passes, continue with [training](../README.md#run)
and [evaluation](../README.md#evaluate-on-nuscenes). The default four-GPU
pretraining and the two-GPU alternative differ in per-device negatives.
Dependency resolution and patch application are not end-to-end verification.

## Compatibility changes

- [MinkowskiEngine v0.5.4](https://github.com/NVIDIA/MinkowskiEngine/tree/9f81ae66b33b883cd08ee4f64d08cf633608b118)
  ([MIT](https://github.com/NVIDIA/MinkowskiEngine/blob/9f81ae66b33b883cd08ee4f64d08cf633608b118/LICENSE)):
  [cuda.patch](cuda.patch) adds missing headers, avoids a conflicting NVTX
  profiling macro, preserves the map deleter with an explicit shared pointer
  and removes the upstream uninstall and build cleanup.
- [PyTorch Lightning 1.5.0](https://pypi.org/project/pytorch-lightning/1.5.0/)
  (Apache-2.0): [lightning.patch](lightning.patch) adapts enum formatting
  and scheduler detection to Python 3.11 and PyTorch 2.8.
- [Runtime hooks](hooks/sitecustomize.py) restore legacy imports and the
  original non-antialiased tensor resize defaults. Floating-point results
  can still vary across software versions and hardware.
