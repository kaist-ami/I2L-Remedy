"""CPU smoke tests for the unsynchronized sweep and superpixel caches."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import prepare
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pairing import correct_motion, load_pair


def check_splits():
    from nuscenes.utils.splits import create_splits_scenes

    splits = create_splits_scenes()
    train = [{"name": name} for name in reversed(splits["train"])]
    val = [{"name": name} for name in splits["val"]]
    scenes = val[:1] + train[:1] + val[1:] + train[1:]
    assert len(train) == 700 and len(scenes) == 850
    assert prepare.select_scenes(scenes) == train
    assert prepare.select_scenes(scenes, "all") == scenes
    assert prepare.select_scenes(scenes, start=1, stop=3) == train[1:3]
    assert prepare.select_scenes(scenes, start=699) == train[-1:]
    for records, stop in ((scenes, 701), (scenes[:-1], 1), (scenes + [train[0]], 1)):
        try:
            prepare.select_scenes(records, stop=stop)
        except ValueError:
            continue
        raise AssertionError("Accepted an invalid range or incomplete/duplicate train split")


def check_pair(root, backward):
    # Rigid, asymmetric cluster, shifted by 0.06 m per sweep.
    rng = np.random.default_rng(10)
    points = rng.uniform([4, 1, 0, 0], [8, 3, 2, 1], (90, 4))
    clouds = [points + [i * 0.06, 0, 0, 0] for i in range(11)]
    distances = [np.linalg.norm(c[:, :3], axis=1) for c in clouds]
    # Isolate ICP from the segmentation step, exercised separately below.
    groups = np.full(11 * len(points), 3)
    with patch.object(prepare, "cluster_labels", return_value=groups):
        labels = prepare.annotate(clouds, distances, backward)
    key = 10 if backward else 0
    token = {"token": str(key), "filename": f"samples/LIDAR_TOP/{key}.pcd.bin"}
    path = root / prepare.PPM / f"{key}.npz"
    prepare.write_pair(path, token, {"token": "5"}, *labels)
    _, _, annotations = load_pair(root, token)
    assert (annotations["labels"] == 1003).all()
    corrected = correct_motion(clouds[5].T, annotations)
    np.testing.assert_allclose(corrected.T, clouds[key], atol=1e-5)


def main():
    check_splits()
    for i in (0, 9, 10, 23):
        span, backward = prepare.window(i, 24)
        assert len(span) == 11 and 0 <= span[0] <= span[-1] < 24
        assert span[10 if backward else 0] == i and abs(span[5] - i) == 5
    rng = np.random.default_rng(7)
    cloud = rng.uniform(-10, 10, size=(3000, 4))
    cloud[:, 2] = -1.8
    cloud[:, 3] = 0.5
    cloud[:200, :3] = rng.normal([5, 5, 1], 0.1, size=(200, 3))
    groups = prepare.cluster_labels(cloud, np.linalg.norm(cloud[:, :3], axis=1))
    assert groups.shape == (3000,) and (groups == 1).any()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        Image.new("RGB", (128, 96)).save(root / "frame.png")
        prepare.superpixels(root, {"filename": "frame.png", "token": "test"})
        with Image.open(root / "superpixels/superpixels_slic/test.png") as mask:
            assert mask.size == (128, 96)
        check_pair(root, False)
        check_pair(root, True)
    print("Passed: scene splits, sweep windows, clustering, SLIC, ICP in both directions, cache reader")


if __name__ == "__main__":
    main()
