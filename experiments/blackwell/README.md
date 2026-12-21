# Blackwell · CUDA 12.8

Use Linux x86-64, a compatible driver, the CUDA 12.8 toolkit (`nvcc`, runtime and development headers), GCC/G++ 13, OpenBLAS headers, GNU patch and Conda.

## Build

Run from the repository root in a path without spaces. Start without an existing `runs/blackwell` directory. Set `CUDA_HOME` to your toolkit or place it next to the repository as `cuda-12.8`.

```bash
export CUDA_HOME="$(realpath "${CUDA_HOME:-../cuda-12.8}")"
bash setup.sh blackwell
conda activate i2l-cu128
```

The build stays in `runs/blackwell`. Use `bash experiments/blackwell/python.sh` in place of `python` to load the extensions. Continue with the [model and data checks](../README.md#setup).

## Dependencies

- [MinkowskiEngine 0.5.4](https://github.com/NVIDIA/MinkowskiEngine/tree/9f81ae66b33b883cd08ee4f64d08cf633608b118) ([MIT](https://github.com/NVIDIA/MinkowskiEngine/blob/9f81ae66b33b883cd08ee4f64d08cf633608b118/LICENSE)) · [CUDA patch](cuda.patch)
- [PyTorch Lightning 1.5.0](https://pypi.org/project/pytorch-lightning/1.5.0/) (Apache-2.0) · [compatibility patch](lightning.patch)
- [Runtime hooks](hooks/sitecustomize.py) for imports and non-antialiased resizing.
