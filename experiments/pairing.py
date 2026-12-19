"""Read the PPM cache and correct sweep coordinates for projection only."""

import json
from pathlib import Path

import numpy as np


def load_pair(root, key_lidar):
    token = key_lidar["token"]
    path = Path(root) / "ppm_v1" / f"{token}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run preprocessing/prepare.py first.")
    with np.load(path, allow_pickle=False) as cache:
        key, sweep, split = json.loads(cache["meta"].tobytes())
        labels = cache["labels"].astype(np.int32)
        motion = cache["motion"]
    if key != token or sweep["token"] == key or not 0 < split < len(labels):
        raise ValueError(f"Invalid pair metadata: {path}")
    if motion.ndim != 2 or motion.shape[1] != 8 or not np.isfinite(motion).all():
        raise ValueError(f"Invalid cluster transforms: {path}")
    return sweep, {"labels": labels[:split]}, {"labels": labels[split:], "motion": motion}


def correct_motion(points, annotations):
    """Apply each moving cluster's world-frame rotation (wxyz) and translation."""
    from pyquaternion import Quaternion

    labels = annotations["labels"]
    if len(labels) != points.shape[1]:
        raise ValueError("Point and motion cache lengths differ")
    corrected = points.copy()
    for row in annotations["motion"]:
        ids = np.flatnonzero(labels == int(row[0]))
        corrected[:3, ids] = Quaternion(row[1:5]).rotation_matrix @ points[:3, ids]
        corrected[:3, ids] += row[5:, None]
    return corrected
