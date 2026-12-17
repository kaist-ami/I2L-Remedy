"""Read trusted local PPM caches and transform world points for projection only."""

import json
import pickle
from pathlib import Path

import numpy as np


def load_pair(root, key_lidar):
    path = Path(root) / "ppm_v1" / (key_lidar["token"] + ".npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as cache:
            token, sweep, split = json.loads(cache["meta"].tobytes())
            labels = cache["labels"].astype(np.int32)
            motion = cache["motion"]
        if token != key_lidar["token"] or sweep["token"] == token or not 0 < split < len(labels):
            raise ValueError(f"Invalid pair metadata: {path}")
        return sweep, {"labels": labels[:split]}, {"labels": labels[split:], "motion": motion}
    # Compatibility with the two *trusted* files produced by the original pipeline.
    name = Path(key_lidar["filename"]).name.split(".")[0] + ".pkl"
    tokens = Path(root) / "chunk_tokens_0_5_10sweeps_v2" / name
    labels = Path(root) / "chunk_labels_0_5_compressed_10sweeps_v2" / name
    if not (tokens.is_file() and labels.is_file()):
        raise FileNotFoundError(f"Missing PPM cache {path}. Run preprocessing/prepare.py first.")
    with tokens.open("rb") as handle:
        key, sweep = pickle.load(handle)
    with labels.open("rb") as handle:
        (key_labels, sweep_labels), _ = pickle.load(handle)
    if key["token"] != key_lidar["token"] or key["token"] == sweep["token"]:
        raise ValueError(f"Invalid key/sweep association: {tokens}")
    for annotation in (key_labels, sweep_labels):
        annotation["labels"] = np.asarray(annotation["labels"], dtype=np.int64)
    return sweep, key_labels, sweep_labels


def correct_motion(points, annotations):
    """Apply cached wxyz quaternion and translation; None means identity/zero."""
    from pyquaternion import Quaternion

    corrected = points.copy()
    if "motion" in annotations:
        labels = annotations["labels"]
        if len(labels) != points.shape[1]:
            raise ValueError("Point and motion cache lengths differ")
        for row in annotations["motion"]:
            ids = np.flatnonzero(labels == int(row[0]))
            rotation = Quaternion(row[1:5]).rotation_matrix
            corrected[:3, ids] = rotation @ points[:3, ids]
            corrected[:3, ids] += row[5:, None]
        return corrected
    if not (len(annotations["q"]) == len(annotations["t"]) == points.shape[1]):
        raise ValueError("Point and motion cache lengths differ")
    # The same cluster shares a rotation. Do not recompute it for every camera.
    matrices = {}
    for index, (q, t) in enumerate(zip(annotations["q"], annotations["t"])):
        if q is not None:
            key = tuple(q)
            if key not in matrices:
                matrices[key] = Quaternion(q).rotation_matrix
            corrected[:3, index] = matrices[key] @ points[:3, index]
        if t is not None:
            corrected[:3, index] += t
    return corrected
