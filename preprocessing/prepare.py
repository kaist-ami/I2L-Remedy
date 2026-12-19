"""Prepare the SLidR training caches (archived 0/5-sweep recipe)."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
           "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
PPM = "ppm_v1"


def window(i, size):
    """Return chronological sweep indices and whether the keyframe is last."""
    if size < 11:
        raise ValueError("a scene must contain at least 11 LiDAR sweeps")
    # Use future sweeps when fewer than ten precede the keyframe.
    backward = i >= 10
    start = i - 10 if backward else i
    if start + 11 > size:
        raise ValueError("not enough sweeps before or after keyframe")
    return range(start, start + 11), backward


def world_cloud(nusc, lidar_sweep):
    import numpy as np
    from nuscenes.utils.data_classes import LidarPointCloud
    from pyquaternion import Quaternion

    pcl_path = os.path.join(nusc.dataroot, lidar_sweep["filename"])
    pc = LidarPointCloud.from_file(pcl_path)

    distance = np.sqrt(pc.points[0]**2 + pc.points[1]**2 + pc.points[2]**2)

    cs_record = nusc.get(
        "calibrated_sensor", lidar_sweep["calibrated_sensor_token"]
    )
    pc.rotate(Quaternion(cs_record["rotation"]).rotation_matrix)
    pc.translate(np.array(cs_record["translation"]))

    ep_record = nusc.get("ego_pose", lidar_sweep["ego_pose_token"])
    pc.rotate(Quaternion(ep_record["rotation"]).rotation_matrix)
    pc.translate(np.array(ep_record["translation"]))
    return pc.points.T, distance


def cluster_labels(cloud, distance):
    """Label ground (0), ego (1), unassigned (2), and up to 300 clusters."""
    import hdbscan
    import numpy as np
    import pypatchworkpp

    if Path(pypatchworkpp.__file__).resolve().parent != Path(__file__).resolve().parent:
        raise RuntimeError("Use preprocessing/build_patchwork.py to build the pinned binding locally")
    params = pypatchworkpp.Parameters()
    params.verbose = False
    ground = pypatchworkpp.patchworkpp(params)
    centered = cloud - np.mean(cloud, axis=0)
    ground.estimateGround(np.column_stack((centered, np.arange(len(cloud)))))
    labels = np.full(len(cloud), 2, dtype=np.int32)
    labels[np.asarray(ground.getGroundIndices(), dtype=int).ravel()] = 0
    labels[distance < 3] = 1
    ids = np.flatnonzero(labels == 2)
    if len(ids) < 50:
        return labels
    clusterer = hdbscan.HDBSCAN(
        algorithm="best", alpha=1., approx_min_span_tree=True, gen_min_span_tree=False,
        leaf_size=100, metric="euclidean", min_cluster_size=50, min_samples=None,
        core_dist_n_jobs=1,
    )
    raw = clusterer.fit_predict(cloud[ids, :3].astype(np.float64))
    values, counts = np.unique(raw[raw >= 0], return_counts=True)
    keep = values[counts.argsort()[::-1][:300]]
    # Reserve labels >= 1000 for moving clusters.
    mask = np.isin(raw, keep)
    kept = raw[mask]
    if len(kept) and kept.max() >= 997:
        kept = np.searchsorted(np.sort(keep), kept)
    labels[ids[mask]] = kept + 3
    return labels


def register(parts, key, threshold):
    """Chain the middle sweep toward the keyframe, skipping weak ICP fits."""
    import numpy as np
    import open3d as o3d

    reg = o3d.pipelines.registration
    method = reg.TransformationEstimationPointToPoint()
    criteria = reg.ICPConvergenceCriteria(max_iteration=50)
    transform = np.eye(4)
    source = parts[5]
    step = 1 if key == 10 else -1
    for j in range(5 + step, key + step, step):
        target = parts[j]
        if not len(source) or not len(target):
            continue
        fit = reg.registration_icp(
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source)),
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target)),
            threshold, np.eye(4), method, criteria,
        )
        if fit.fitness >= 1 / (1 + 0.01 * min(len(target), len(source))):
            transform = fit.transformation @ transform
            source = source @ fit.transformation[:3, :3].T + fit.transformation[:3, 3]
    return transform


def annotate(clouds, distances, backward, moving_threshold=0.5, icp_threshold=0.5):
    """Use all 11 sweeps for motion detection, but save only the consumed pair."""
    import numpy as np
    from pyquaternion import Quaternion

    key = 10 if backward else 0
    labels = cluster_labels(np.concatenate(clouds), np.concatenate(distances))
    edges = np.cumsum([len(pc) for pc in clouds])
    per_frame = np.split(labels, edges[:-1])
    # Group once, in point order, instead of rescanning all sweeps per cluster.
    active = np.flatnonzero(labels >= 3)
    ordered = active[np.argsort(labels[active], kind="stable")]
    boundaries = np.flatnonzero(np.diff(labels[ordered])) + 1
    motion = []
    for ids in np.split(ordered, boundaries):
        if not len(ids):
            continue
        frame_ids = np.split(ids, np.searchsorted(ids, edges[:-1]))
        parts = [pc[indices - offset, :3] for pc, indices, offset in
                 zip(clouds, frame_ids, [0, *edges[:-1]])]
        centers = np.stack([points.mean(0) for points in parts if len(points)])
        if not (np.ptp(centers[:, :2], axis=0) > moving_threshold).any():
            continue
        labels[ids] += 1000
        if not len(frame_ids[5]):
            continue
        trans = register(parts, key, icp_threshold)
        if not np.array_equal(trans, np.eye(4)):
            q = Quaternion(matrix=trans[:3, :3]).elements
            motion.append([labels[ids[0]], *q, *trans[:3, 3]])
    return per_frame[key], per_frame[5], np.asarray(motion, dtype=np.float64).reshape(-1, 8)


def write_pair(path, key, sweep, key_labels, sweep_labels, motion):
    """One non-pickle archive per pair; preserve float64 transforms and point order."""
    import numpy as np

    labels = np.concatenate((key_labels, sweep_labels))
    if labels.min() < 0 or labels.max() > 65535:
        raise ValueError("PPM label outside the supported uint16 range")
    metadata = json.dumps([key["token"], sweep, len(key_labels)], separators=(",", ":"))
    save(path, lambda f: np.savez_compressed(
        f, meta=np.frombuffer(metadata.encode(), dtype=np.uint8),
        labels=labels.astype(np.uint16), motion=motion,
    ))


def save(path, writer):
    """Atomically publish one cache entry so an interrupted run can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            writer(tmp)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def superpixels(root, camera):
    import numpy as np
    from PIL import Image
    from skimage.segmentation import slic

    output = root / "superpixels" / "superpixels_slic" / (camera["token"] + ".png")
    if output.is_file():
        return
    with Image.open(root / camera["filename"]) as image:
        labels = slic(np.asarray(image), n_segments=150, compactness=6, sigma=3.0,
                      start_label=0)
    if labels.max() >= 256:
        raise ValueError("SLIC labels overflow uint8")
    mask = Image.fromarray(labels.astype(np.uint8))
    save(output, lambda f: mask.save(f, format="PNG"))


def scene_sweeps(nusc, scene):
    sample = nusc.get("sample", scene["first_sample_token"])
    token = sample["data"]["LIDAR_TOP"]
    sweeps = []
    while token:
        item = nusc.get("sample_data", token)
        sweeps.append(item)
        token = item["next"]
    return sweeps


def process_scene(nusc, scene, root, mode, first_pair=False):
    sweeps = scene_sweeps(nusc, scene)
    for i, key in enumerate(sweeps):
        if not key["is_key_frame"]:
            continue
        if first_pair and i > 0:
            break
        if mode != "motion":
            data = nusc.get("sample", key["sample_token"])["data"]
            for name in CAMERAS:
                superpixels(root, nusc.get("sample_data", data[name]))
        if mode == "slic":
            continue
        path = root / PPM / (key["token"] + ".npz")
        if path.is_file():
            continue
        span, backward = window(i, len(sweeps))
        clouds, distances = zip(*(world_cloud(nusc, sweeps[j]) for j in span))
        write_pair(path, key, sweeps[span[5]], *annotate(clouds, distances, backward))


def select_scenes(scenes, split="train", start=0, stop=None):
    """Filter in metadata order before applying the half-open work range."""
    from nuscenes.utils.splits import create_splits_scenes

    splits = create_splits_scenes()
    names = set(splits["train"])
    if split == "all":
        names.update(splits["val"])
    elif split != "train":
        raise ValueError(f"Unknown split: {split}")
    selected = [scene for scene in scenes if scene["name"] in names]
    if len(selected) != len(names) or {scene["name"] for scene in selected} != names:
        raise ValueError(f"Expected all {len(names)} {split} scenes exactly once in v1.0-trainval")
    if stop is None:
        stop = len(selected)
    if not 0 <= start < stop <= len(selected):
        raise ValueError(f"Expected 0 <= start < stop <= {len(selected)} for --split {split}")
    return selected[start:stop]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="nuScenes data root")
    parser.add_argument("--split", choices=("train", "all"), default="train",
                        help="700 training scenes (default) or all 850 trainval scenes")
    parser.add_argument("--start", type=int, default=0, help="first index in the selected split")
    parser.add_argument("--stop", type=int, help="exclusive end index in the selected split")
    parser.add_argument("--mode", choices=("all", "motion", "slic"), default="all")
    parser.add_argument("--first-pair", action="store_true",
                        help="only prepare the first keyframe of the first selected scene")
    args = parser.parse_args()

    if sys.platform == "linux" and args.mode in ("slic", "all"):
        os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

    if args.mode != "slic" and not (args.root / "sweeps/LIDAR_TOP").is_dir():
        parser.error("PPM requires intermediate sweeps/LIDAR_TOP, not just keyframes")
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(args.root), verbose=False)
    try:
        scenes = select_scenes(nusc.scene, args.split, args.start, args.stop)
    except ValueError as error:
        parser.error(str(error))
    for i, scene in enumerate(scenes, start=args.start):
        print(f"Preparing {args.split} scene {i} ({scene['name']})", flush=True)
        process_scene(nusc, scene, args.root, args.mode, args.first_pair)
        if args.first_pair:
            break


if __name__ == "__main__":
    main()
