# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""Load a keyframe and its motion-corrected sweep as a single training pair."""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from pairing import correct_motion, load_pair
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT",
)


class Scan(NamedTuple):
    coords: torch.Tensor
    features: torch.Tensor
    images: torch.Tensor
    masks: torch.Tensor
    points: torch.Tensor
    pixels: torch.Tensor
    labels: torch.Tensor


class FourGroupSampler(DistributedSampler):
    """Pad to four logical ranks before striding by physical device."""

    def __init__(self, dataset, devices, shuffle, rank=None):
        if devices not in (1, 2, 4):
            raise ValueError("Four groups require 1, 2 or 4 GPUs")
        super().__init__(
            dataset,
            num_replicas=devices,
            rank=0 if devices == 1 else rank,
            shuffle=shuffle,
            seed=int(os.getenv("PL_GLOBAL_SEED", "0")),
        )
        self.total_size = 4 * ((len(dataset) + 3) // 4)
        self.num_samples = self.total_size // devices


def collate(pairs):
    """Interleave key and sweep; index voxels and camera views across the batch."""
    scans = [scan for pair in pairs for scan in pair]
    coords = torch.cat([s.coords for s in scans])
    pixels = torch.cat([s.pixels for s in scans])
    points = torch.cat([s.points for s in scans])
    sync = torch.empty(len(points))
    voxel = match = camera = 0
    for i, scan in enumerate(scans):
        coords[voxel:voxel + len(scan.coords), 0] = i
        rows = slice(match, match + len(scan.points))
        points[rows] += voxel
        pixels[rows, 0] += camera
        sync[rows] = float(i % 2 == 0)
        voxel += len(scan.coords)
        match += len(scan.points)
        camera += len(scan.images)
    masks = torch.cat([s.masks for s in scans]).int()
    return {
        "pair_count": len(pairs),
        "region_count": int(masks.max()) + 1,
        "sinput_C": coords,
        "sinput_F": torch.cat([s.features for s in scans]),
        "input_I": torch.cat([s.images for s in scans]),
        "superpixels": masks,
        "pairing_points": points,
        "pairing_images": pixels,
        "pairing_labels": torch.cat([s.labels for s in scans]),
        "is_syncs": sync,
    }


def frames(nusc, phase, step):
    """Preserve nuScenes metadata order and SLidR's verification split."""
    from nuscenes.utils.splits import create_splits_scenes
    from pretrain.dataloader_nuscenes import CUSTOM_SPLIT

    names = set(create_splits_scenes()["train"])
    if phase == "parametrizing":
        names.difference_update(CUSTOM_SPLIT)
    elif phase == "verifying":
        names = set(CUSTOM_SPLIT)
    elif phase != "train":
        raise ValueError(f"Unknown pretraining split: {phase}")

    scenes = [s for s in nusc.scene if s["name"] in names]
    for scene in scenes[step - 1::step]:
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            yield sample["data"]
            token = sample["next"]


def transform(cloud, pose, inverse=False):
    from pyquaternion import Quaternion

    rotation = Quaternion(pose["rotation"]).rotation_matrix
    translation = np.asarray(pose["translation"])
    if inverse:
        cloud.translate(-translation)
        cloud.rotate(rotation.T)
    else:
        cloud.rotate(rotation)
        cloud.translate(translation)


def project(world, pose, sensor, height, width, camera, labels):
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import view_points

    cloud = LidarPointCloud(world.points.copy())
    transform(cloud, pose, inverse=True)
    transform(cloud, sensor, inverse=True)
    x, y, _ = view_points(cloud.points[:3], np.asarray(sensor["camera_intrinsic"]), normalize=True)
    visible = (cloud.points[2] > 1) & (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
    ids = np.flatnonzero(visible)
    return np.column_stack((
        ids, np.full_like(ids, camera), np.rint(y[ids]), np.rint(x[ids]), labels[ids]
    )).astype(np.int64)


def read_image(path, rgb=False):
    from PIL import Image

    with Image.open(path) as image:
        if rgb:
            return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)
        return torch.from_numpy(np.array(image))


class PairedScans(Dataset):
    def __init__(self, nusc, phase, config, cloud_transforms=None):
        self.nusc = nusc
        self.root = Path(nusc.dataroot)
        self.rows = list(frames(nusc, phase, config["dataset_skip_step"]))
        self.config = config
        self.cloud_transforms = cloud_transforms
        self.training = phase == "parametrizing"
        self.masks = self.root / "superpixels" / ("superpixels_" + config["superpixels_type"])

    def __len__(self):
        return len(self.rows)

    def load_scan(self, record, annotation):
        from nuscenes.utils.data_classes import LidarPointCloud

        world = LidarPointCloud.from_file(str(self.root / record["filename"]))
        if len(annotation["labels"]) != world.points.shape[1]:
            raise ValueError(f"PPM and LiDAR point counts differ: {record['filename']}")
        # Only projection uses the corrected world coordinates.
        raw = torch.from_numpy(world.points.T.copy())
        transform(world, self.nusc.get("calibrated_sensor", record["calibrated_sensor_token"]))
        transform(world, self.nusc.get("ego_pose", record["ego_pose_token"]))
        if self.config["icp"] and "motion" in annotation:
            world.points = correct_motion(world.points, annotation)
        return raw, world

    def views(self, row, clouds, annotations):
        cameras = list(CAMERAS[:1] if self.config["only_front"] else CAMERAS)
        if self.training:
            np.random.shuffle(cameras)
        images, masks = [], []
        matches = [[], []]
        for i, name in enumerate(cameras):
            cam = self.nusc.get("sample_data", row[name])
            image = read_image(self.root / cam["filename"], rgb=True)
            images.append(image)
            masks.append(read_image(self.masks / (cam["token"] + ".png")))
            pose = self.nusc.get("ego_pose", cam["ego_pose_token"])
            sensor = self.nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
            for rows, cloud, annotation in zip(matches, clouds, annotations):
                rows.append(project(cloud, pose, sensor, *image.shape[-2:], i, annotation["labels"]))
        return images, masks, [np.concatenate(rows) for rows in matches]

    def encode(self, xyz, intensity, images, masks, matches):
        from augment import augment_views, drop_cuboid
        from MinkowskiEngine.utils import sparse_quantize

        transforms = self.config["transforms_mixed"] if self.training else ()
        if "DropCuboids" in transforms:
            xyz, intensity, matches = drop_cuboid(xyz, intensity, matches, len(images))
        images, masks, matches = augment_views(
            images, masks, matches, self.config["crop_size"],
            self.config["crop_ratio"] if self.training else None, "FlipHorizontal" in transforms,
        )
        coords, first, inverse = sparse_quantize(
            (xyz / self.config["voxel_size"]).contiguous(), return_index=True, return_inverse=True,
        )
        coords = torch.cat((coords.new_zeros(len(coords), 1), coords), dim=1)
        rows = torch.from_numpy(matches)
        return Scan(coords, intensity[first], images, masks, inverse[rows[:, 0]], rows[:, 1:4], rows[:, 4])

    def __getitem__(self, index):
        row = self.rows[index]
        key = self.nusc.get("sample_data", row["LIDAR_TOP"])
        sweep, key_labels, sweep_labels = load_pair(self.root, key)
        annotations = (key_labels, sweep_labels)
        scans, clouds = zip(self.load_scan(key, key_labels), self.load_scan(sweep, sweep_labels))
        images, masks, matches = self.views(row, clouds, annotations)
        xyz = [scan[:, :3].contiguous() for scan in scans]
        if self.cloud_transforms:
            xyz = [self.cloud_transforms(points) for points in xyz]
        return tuple(
            self.encode(points, scan[:, 3:], images, masks, pairs)
            for points, scan, pairs in zip(xyz, scans, matches)
        )
