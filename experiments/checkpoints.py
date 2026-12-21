"""Save the training recipe without machine-specific data or output paths."""

from pathlib import Path


def saved_config(config):
    return {k: v for k, v in config.items() if k not in ("root", "working_dir")}


def save_checkpoint(path, config, **state):
    import torch

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(dict(state, config=saved_config(config)), tmp)
    tmp.replace(path)
