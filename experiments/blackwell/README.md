# Blackwell · CUDA 12.8

Use Linux x86-64, a compatible driver, the CUDA 12.8 toolkit (including `nvcc` and cuSPARSE headers), GCC/G++ 13, OpenBLAS headers, GNU patch and Conda.

## Build

Run from the repository root in a path without spaces. Use a fresh `runs/blackwell` directory. Skip the clone if the pinned SLidR checkout is already present.

```bash
git clone https://github.com/valeoai/SLidR.git ../SLidR
git -C ../SLidR switch --detach 7e47b91fd52f5b473650baeff7725b87a6f4f2c1
conda env create -f experiments/blackwell/environment.yml
conda activate i2l-cu128
export CUDA_HOME=/usr/local/cuda-12.8
bash experiments/blackwell/build.sh
```

## Check and run

Prepare the [dataset and MoCo weights](../README.md#inputs-and-checks). Keep `i2l-cu128` active and use `bash experiments/blackwell/python.sh` instead of `python`.

```bash
CUDA_VISIBLE_DEVICES="" bash experiments/blackwell/python.sh experiments/check.py \
  --slidr ../SLidR --backbones

# Select a free GPU and a fresh output directory for one real batch.
CUDA_VISIBLE_DEVICES=0 bash experiments/blackwell/python.sh experiments/run.py pretrain \
  --slidr ../SLidR --root /data/nuscenes --output runs/smoke-cu128 \
  --gpus 1 --batch-size 1 --workers 0 --smoke
```

Continue with [training](../README.md#run) and [evaluation](../README.md#evaluate-on-nuscenes).

## Dependencies

- [MinkowskiEngine 0.5.4](https://github.com/NVIDIA/MinkowskiEngine/tree/9f81ae66b33b883cd08ee4f64d08cf633608b118) ([MIT](https://github.com/NVIDIA/MinkowskiEngine/blob/9f81ae66b33b883cd08ee4f64d08cf633608b118/LICENSE)) · [CUDA patch](cuda.patch)
- [PyTorch Lightning 1.5.0](https://pypi.org/project/pytorch-lightning/1.5.0/) (Apache-2.0) · [compatibility patch](lightning.patch)
- [Runtime hooks](hooks/sitecustomize.py) for imports and non-antialiased resizing.
