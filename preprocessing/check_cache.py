"""Verify cached PPM labels and corrected point coordinates."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pairing import correct_motion, load_pair


def compare(root, moving, size=32000):
    rng = np.random.default_rng(21)
    # Random order avoids assuming adjacent point IDs always belong together.
    labels = rng.integers(0, 100, size, dtype=np.int64)
    labels[labels < moving] += 1003
    key_labels = rng.integers(0, 100, size, dtype=np.int64)
    motion = np.array([[1003 + i, np.cos(.01*i), 0, np.sin(.01*i), 0, .1*i, .5, .3]
                       for i in range(moving)], dtype=np.float64).reshape(-1, 8)
    key = {"token": "key", "filename": "samples/LIDAR_TOP/key.pcd.bin"}
    sweep = {"token": "middle", "filename": "sweeps/LIDAR_TOP/middle.pcd.bin"}
    path = root / prepare.PPM / "key.npz"
    prepare.write_pair(path, key, sweep, key_labels, labels, motion)
    loaded, ka, sa = load_pair(root, key)
    assert loaded == sweep
    np.testing.assert_array_equal(ka["labels"], key_labels)
    np.testing.assert_array_equal(sa["labels"], labels)
    points = rng.normal(size=(4, size)).astype(np.float32)
    from pyquaternion import Quaternion

    expected = points.copy()
    for i, label in enumerate(labels):
        if label >= 1003:
            row = motion[label - 1003]
            expected[:3, i] = Quaternion(row[1:5]).rotation_matrix @ points[:3, i]
            expected[:3, i] += row[5:]
    np.testing.assert_allclose(correct_motion(points, sa), expected, rtol=1e-6, atol=1e-6)


def check_train(root):
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-trainval", dataroot=str(root), verbose=False)
    masks = root / "superpixels/superpixels_slic"
    pairs = 0
    for scene in prepare.select_scenes(nusc.scene):
        sweeps = prepare.scene_sweeps(nusc, scene)
        for i, key in enumerate(sweeps):
            if not key["is_key_frame"]:
                continue
            span, _ = prepare.window(i, len(sweeps))
            sweep, a, b = load_pair(root, key)
            expected = sweeps[span[5]]
            if any(sweep[k] != expected[k] for k in ("token", "filename")):
                raise ValueError(f"Wrong sweep for {key['token']}")
            for scan, labels in ((key, a["labels"]), (expected, b["labels"])):
                # Five float32 values per nuScenes return.
                if (root / scan["filename"]).stat().st_size != 20 * len(labels):
                    raise ValueError(f"Point count mismatch: {scan['filename']}")
            if not np.allclose(np.linalg.norm(b["motion"][:, 1:5], axis=1), 1):
                raise ValueError(f"Invalid rotation for {key['token']}")
            data = nusc.get("sample", key["sample_token"])["data"]
            for camera in prepare.CAMERAS:
                mask = masks / (data[camera] + ".png")
                if not mask.stat().st_size:
                    raise ValueError(f"Empty SLIC mask: {mask}")
            pairs += 1
    if pairs != 28130:
        raise ValueError(f"Expected 28,130 training pairs, found {pairs}")
    print(f"Checked {pairs:,} PPM pairs and {pairs * len(prepare.CAMERAS):,} SLIC files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Also check all prepared training pairs")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        for count in (0, 10, 30):
            compare(Path(tmp), count)
    print("Passed: PPM labels and point coordinates")
    if args.root:
        check_train(args.root)
