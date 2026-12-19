# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""SLidR data interface adapted for a keyframe and a PPM-corrected sweep."""

import copy
import os

import numpy as np
import torch
from pairing import correct_motion, load_pair
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

CUSTOM_SPLIT = [
    "scene-0008",
    "scene-0009",
    "scene-0019",
    "scene-0029",
    "scene-0032",
    "scene-0042",
    "scene-0045",
    "scene-0049",
    "scene-0052",
    "scene-0054",
    "scene-0056",
    "scene-0066",
    "scene-0067",
    "scene-0073",
    "scene-0131",
    "scene-0152",
    "scene-0166",
    "scene-0168",
    "scene-0183",
    "scene-0190",
    "scene-0194",
    "scene-0208",
    "scene-0210",
    "scene-0211",
    "scene-0241",
    "scene-0243",
    "scene-0248",
    "scene-0259",
    "scene-0260",
    "scene-0261",
    "scene-0287",
    "scene-0292",
    "scene-0297",
    "scene-0305",
    "scene-0306",
    "scene-0350",
    "scene-0352",
    "scene-0358",
    "scene-0361",
    "scene-0365",
    "scene-0368",
    "scene-0377",
    "scene-0388",
    "scene-0391",
    "scene-0395",
    "scene-0413",
    "scene-0427",
    "scene-0428",
    "scene-0438",
    "scene-0444",
    "scene-0452",
    "scene-0453",
    "scene-0459",
    "scene-0463",
    "scene-0464",
    "scene-0475",
    "scene-0513",
    "scene-0533",
    "scene-0544",
    "scene-0575",
    "scene-0587",
    "scene-0589",
    "scene-0642",
    "scene-0652",
    "scene-0658",
    "scene-0669",
    "scene-0678",
    "scene-0687",
    "scene-0701",
    "scene-0703",
    "scene-0706",
    "scene-0710",
    "scene-0715",
    "scene-0726",
    "scene-0735",
    "scene-0740",
    "scene-0758",
    "scene-0786",
    "scene-0790",
    "scene-0804",
    "scene-0806",
    "scene-0847",
    "scene-0856",
    "scene-0868",
    "scene-0882",
    "scene-0897",
    "scene-0899",
    "scene-0976",
    "scene-0996",
    "scene-1012",
    "scene-1015",
    "scene-1016",
    "scene-1018",
    "scene-1020",
    "scene-1024",
    "scene-1044",
    "scene-1058",
    "scene-1094",
    "scene-1098",
    "scene-1107",
]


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


def minkunet_collate_pair_fn(list_data):
    """Interleave each keyframe with its sweeps and collate each field once."""
    nsweeps = len(list_data[0][9])
    ncams = list_data[0][2].shape[0]
    # Empty tensors retain the original dtype promotion, e.g. uint8 masks to int32.
    parts = {
        "sinput_C": [torch.empty(0, dtype=torch.int)],
        "sinput_F": [torch.empty(0, dtype=torch.float)],
        "input_I": [torch.empty(0, dtype=torch.float)],
        "pairing_points": [torch.empty(0, dtype=torch.int)],
        "pairing_images": [torch.empty(0, dtype=torch.int)],
        "superpixels": [torch.empty(0, dtype=torch.int)],
        "pairing_labels": [torch.empty(0, dtype=torch.int)],
        "labels": [torch.empty(0, dtype=torch.int)],
        "is_syncs": [],
    }
    spans = []
    for batch_id, sample in enumerate(list_data):
        # The first nine fields are the keyframe; the next nine are lists of sweeps.
        for i, frame in enumerate((sample[:9], *zip(*sample[9:]))):
            coords, feats, images, points, pixels, _, masks, pair_labels, labels = frame
            parts["sinput_C"].append(coords)
            parts["sinput_F"].append(feats)
            parts["input_I"].append(images)
            parts["pairing_points"].append(points)
            parts["pairing_images"].append(torch.as_tensor(pixels))
            parts["superpixels"].append(masks)
            parts["pairing_labels"].append(torch.as_tensor(pair_labels))
            parts["labels"].append(torch.as_tensor(labels))
            parts["is_syncs"].append(torch.full((len(pair_labels),), float(i == 0)))
            spans.append((batch_id * (nsweeps + 1) + i, i == 0, len(coords), len(points)))

    batch = {"pair_count": len(list_data)}
    for name, chunks in parts.items():
        batch[name] = torch.cat(chunks)
        if name == "superpixels":
            batch["region_count"] = int(batch[name].max()) + 1

    voxel_offset = pair_offset = 0
    for frame_id, is_key, n_voxels, n_pairs in spans:
        frame_ids = batch["sinput_C"][voxel_offset : voxel_offset + n_voxels, 0]
        if is_key:
            frame_ids.fill_(frame_id)
        else:
            frame_ids.add_(frame_id)
        pairs = slice(pair_offset, pair_offset + n_pairs)
        batch["pairing_points"][pairs] += voxel_offset
        batch["pairing_images"][pairs, 0] += frame_id * ncams
        voxel_offset += n_voxels
        pair_offset += n_pairs

    return batch


class NuScenesMatchDataset(Dataset):
    """Match LiDAR points to camera pixels by projection."""

    def __init__(
        self,
        phase,
        config,
        shuffle=False,
        cloud_transforms=None,
        mixed_transforms=None,
        **kwargs,
    ):
        self.phase = phase
        self.shuffle = shuffle
        self.cloud_transforms = cloud_transforms
        self.mixed_transforms = mixed_transforms
        self.only_front = config["only_front"]
        self.voxel_size = config["voxel_size"]

        self.superpixels_type = config["superpixels_type"]

        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.splits import create_splits_scenes

        self.dataroot = config["root"]

        if "cached_nuscenes" in kwargs:
            self.nusc = kwargs["cached_nuscenes"]
        else:
            if phase in ("mini_train", "mini_val"):
                self.nusc = NuScenes(version="v1.0-mini", dataroot=self.dataroot, verbose=False)
            else:
                self.nusc = NuScenes(version="v1.0-trainval", dataroot=self.dataroot, verbose=False)

        self.icp = config["icp"]
        self.lidar_nSamples = 1
        self.list_keyframes = []

        try:
            skip_ratio = config["dataset_skip_step"]
        except KeyError:
            skip_ratio = 1
        skip_counter = 0

        if phase in ("train", "val", "test", "mini_train", "mini_val"):
            phase_scenes = create_splits_scenes()[phase]
        elif phase == "parametrizing":
            phase_scenes = list(set(create_splits_scenes()["train"]) - set(CUSTOM_SPLIT))
        elif phase == "verifying":
            phase_scenes = CUSTOM_SPLIT

        for scene_idx in range(len(self.nusc.scene)):
            scene = self.nusc.scene[scene_idx]
            if scene["name"] in phase_scenes:
                skip_counter += 1
                if skip_counter % skip_ratio == 0:
                    self.create_list_of_scans(scene)

    def create_list_of_scans(self, scene):

        current_sample_token = scene["first_sample_token"]

        list_data = []
        while current_sample_token != "":
            current_sample = self.nusc.get("sample", current_sample_token)
            list_data.append(current_sample["data"])
            current_sample_token = current_sample["next"]

        self.list_keyframes.extend(list_data)

    def sensor2global(self, _pc, lidar):

        from pyquaternion import Quaternion

        pc = copy.deepcopy(_pc)

        cs_record = self.nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"])
        pc.rotate(Quaternion(cs_record["rotation"]).rotation_matrix)
        pc.translate(np.array(cs_record["translation"]))

        poserecord = self.nusc.get("ego_pose", lidar["ego_pose_token"])
        pc.rotate(Quaternion(poserecord["rotation"]).rotation_matrix)
        pc.translate(np.array(poserecord["translation"]))

        return pc

    def global2sensor(self, _pc, cam):

        from pyquaternion import Quaternion

        pc = copy.deepcopy(_pc)

        poserecord = self.nusc.get("ego_pose", cam["ego_pose_token"])
        pc.translate(-np.array(poserecord["translation"]))
        pc.rotate(Quaternion(poserecord["rotation"]).rotation_matrix.T)

        cs_record = self.nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
        pc.translate(-np.array(cs_record["translation"]))
        pc.rotate(Quaternion(cs_record["rotation"]).rotation_matrix.T)

        return pc

    def pairing(self, cam_sensor_pc, cam, min_dist, im, is_garbage):

        depths = cam_sensor_pc.points[2, :]

        from nuscenes.utils.geometry_utils import view_points

        points = view_points(
            cam_sensor_pc.points[:3, :],
            np.array(
                self.nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])["camera_intrinsic"]
            ),
            normalize=True,
        )

        points = points[:2].T
        mask = np.ones(depths.shape[0], dtype=bool)

        mask = np.logical_and(mask, depths > min_dist)

        mask = np.logical_and(mask, points[:, 0] > 0)
        mask = np.logical_and(mask, points[:, 0] < im.shape[1] - 1)
        mask = np.logical_and(mask, points[:, 1] > 0)
        mask = np.logical_and(mask, points[:, 1] < im.shape[0] - 1)

        if is_garbage is not None:
            mask = mask * ~is_garbage

        matching_points = np.where(mask)[0]
        matching_pixels = np.round(np.flip(points[matching_points], axis=1)).astype(np.int64)

        return matching_points, mask, matching_pixels

    def map_pointcloud_to_image(self, key_data, min_dist: float = 1.0):
        """
        Project LiDAR points onto the image plane. Adapted from nuscenes-devkit:
        https://github.com/nutonomy/nuscenes-devkit.
        :param min_dist: Distance from the camera below which points are discarded.
        """
        from nuscenes.utils.data_classes import LidarPointCloud
        from PIL import Image

        key_lidar = self.nusc.get("sample_data", key_data["LIDAR_TOP"])
        pcl_path = os.path.join(self.nusc.dataroot, key_lidar["filename"])
        key_pc_orig = LidarPointCloud.from_file(pcl_path)
        key_pc_ref = key_pc_orig.points

        sweep_lidar, key_labels, sweep_labels = load_pair(self.dataroot, key_lidar)
        sweeps_lidar = [sweep_lidar]
        sweeps_labels = [sweep_labels]
        sweep_pc_refs = []
        sweep_origs = []

        for sweep_lidar in sweeps_lidar:
            pcl_path = os.path.join(self.nusc.dataroot, sweep_lidar["filename"])
            sweep_pc_orig = LidarPointCloud.from_file(pcl_path)
            sweep_origs.append(sweep_pc_orig)
            sweep_pc_refs.append(sweep_pc_orig.points)

        images = []
        superpixels = []

        key_pairing_points = np.empty(0, dtype=np.int64)
        key_pairing_labels = np.empty(0, dtype=np.int64)
        key_pairing_images = np.empty((0, 3), dtype=np.int64)

        sweep_pairing_points = []
        sweep_pairing_labels = []
        sweep_pairing_images = []
        for _ in range(self.lidar_nSamples):
            sweep_pairing_points.append(np.empty(0, dtype=np.int64))
            sweep_pairing_labels.append(np.empty(0, dtype=np.int64))
            sweep_pairing_images.append(np.empty((0, 3), dtype=np.int64))

        if self.only_front:
            camera_list = ["CAM_FRONT"]
        else:
            camera_list = [
                "CAM_FRONT",
                "CAM_FRONT_RIGHT",
                "CAM_BACK_RIGHT",
                "CAM_BACK",
                "CAM_BACK_LEFT",
                "CAM_FRONT_LEFT",
            ]

        if self.shuffle:
            np.random.shuffle(camera_list)

        _key_global_pc = self.sensor2global(key_pc_orig, key_lidar)

        _sweep_global_pcs = []
        for sweep_orig, sweep_lidar in zip(sweep_origs, sweeps_lidar):
            _sweep_global_pcs.append(self.sensor2global(sweep_orig, sweep_lidar))

        if (
            len(key_labels["labels"]) != key_pc_ref.shape[1]
            or len(sweep_labels["labels"]) != sweep_pc_refs[0].shape[1]
        ):
            raise ValueError(f"Cached labels do not match LiDAR points: {key_lidar['filename']}")
        if self.icp:
            _sweep_global_pcs[0].points = correct_motion(_sweep_global_pcs[0].points, sweep_labels)
        for i, camera_name in enumerate(camera_list):
            key_cam = self.nusc.get("sample_data", key_data[camera_name])
            im = np.array(Image.open(os.path.join(self.nusc.dataroot, key_cam["filename"])))

            sp = Image.open(
                f"{self.dataroot}/superpixels/superpixels_{self.superpixels_type}/{key_cam['token']}.png"
            )
            superpixels.append(np.array(sp))

            key_cam_sensor_pc = self.global2sensor(_key_global_pc, key_cam)

            matching_points, mask, matching_pixels = self.pairing(
                key_cam_sensor_pc, key_cam, min_dist, im, None
            )

            images.append(im.astype(np.float32) / 255)
            key_pairing_points = np.concatenate((key_pairing_points, matching_points))

            matching_labels = key_labels["labels"][mask]

            key_pairing_labels = np.concatenate((key_pairing_labels, matching_labels))

            key_pairing_images = np.concatenate(
                (
                    key_pairing_images,
                    np.concatenate(
                        (
                            np.ones((matching_pixels.shape[0], 1), dtype=np.int64) * i,
                            matching_pixels,
                        ),
                        axis=1,
                    ),
                )
            )

            for j, (_sweep_global_pc, sweep_labels) in enumerate(zip(_sweep_global_pcs, sweeps_labels)):
                sweep_cam_sensor_pc = self.global2sensor(_sweep_global_pc, key_cam)
                matching_points, mask, matching_pixels = self.pairing(
                    sweep_cam_sensor_pc, key_cam, min_dist, im, None
                )
                sweep_pairing_points[j] = np.concatenate((sweep_pairing_points[j], matching_points))

                matching_labels = sweep_labels["labels"][mask]

                sweep_pairing_labels[j] = np.concatenate((sweep_pairing_labels[j], matching_labels))

                sweep_pairing_images[j] = np.concatenate(
                    (
                        sweep_pairing_images[j],
                        np.concatenate(
                            (
                                np.ones((matching_pixels.shape[0], 1), dtype=np.int64) * i,
                                matching_pixels,
                            ),
                            axis=1,
                        ),
                    )
                )

        return (
            key_pc_ref.T,
            images,
            key_pairing_points,
            key_pairing_images,
            key_pairing_labels,
            key_labels,
            sweep_pc_refs,
            sweep_pairing_points,
            sweep_pairing_images,
            sweep_pairing_labels,
            sweeps_labels,
            np.stack(superpixels),
        )

    def __len__(self):
        return len(self.list_keyframes)

    def __getitem__(self, idx):
        (
            key_pc,
            images,
            key_pairing_points,
            key_pairing_images,
            key_pairing_labels,
            key_labels,
            sweeps_pc_refs,
            sweeps_pairing_points,
            sweeps_pairing_images,
            sweeps_pairing_labels,
            sweeps_labels,
            superpixels,
        ) = self.map_pointcloud_to_image(self.list_keyframes[idx])

        superpixels = torch.tensor(superpixels)

        key_intensity = torch.tensor(key_pc[:, 3:])
        key_pc = torch.tensor(key_pc[:, :3])

        sweeps_intensities = []
        sweeps_pcs = []
        for sweep_pc in sweeps_pc_refs:
            sweeps_intensities.append(torch.tensor(sweep_pc.T[:, 3:]))
            sweeps_pcs.append(torch.tensor(sweep_pc.T[:, :3]))

        images = torch.tensor(np.array(images, dtype=np.float32).transpose(0, 3, 1, 2))

        sweeps_images = []
        sweeps_superpixels = []

        if self.cloud_transforms:
            key_pc = self.cloud_transforms(key_pc)
            for i, sweep_pc in enumerate(sweeps_pcs):
                sweeps_pcs[i] = self.cloud_transforms(sweep_pc)
        if self.mixed_transforms:
            (
                key_pc,
                key_intensity,
                key_images,
                key_pairing_points,
                key_pairing_images,
                key_pairing_labels,
                key_labels,
                key_superpixels,
            ) = self.mixed_transforms(
                key_pc,
                key_intensity,
                images,
                key_pairing_points,
                key_pairing_images,
                key_pairing_labels,
                key_labels["labels"],
                superpixels,
            )

            for i, (
                sweep_pc,
                sweep_intensity,
                sweep_pairing_points,
                sweep_pairing_images,
                sweep_pairing_labels,
                sweep_labels,
            ) in enumerate(
                zip(
                    sweeps_pcs,
                    sweeps_intensities,
                    sweeps_pairing_points,
                    sweeps_pairing_images,
                    sweeps_pairing_labels,
                    sweeps_labels,
                )
            ):
                (
                    sweep_pc,
                    sweep_intensity,
                    sweep_images,
                    sweep_pairing_points,
                    sweep_pairing_images,
                    sweep_pairing_labels,
                    sweep_labels,
                    sweep_superpixels,
                ) = self.mixed_transforms(
                    sweep_pc,
                    sweep_intensity,
                    images,
                    sweep_pairing_points,
                    sweep_pairing_images,
                    sweep_pairing_labels,
                    sweep_labels["labels"],
                    superpixels,
                )

                sweeps_pcs[i] = sweep_pc
                sweeps_intensities[i] = sweep_intensity
                sweeps_images.append(sweep_images)
                sweeps_pairing_points[i] = sweep_pairing_points
                sweeps_pairing_images[i] = sweep_pairing_images
                sweeps_pairing_labels[i] = sweep_pairing_labels
                sweeps_labels[i] = sweep_labels
                sweeps_superpixels.append(sweep_superpixels)

        from MinkowskiEngine.utils import sparse_quantize

        key_coords_aug = key_pc / self.voxel_size
        sweeps_coords_aug = [sweep / self.voxel_size for sweep in sweeps_pcs]
        key_discrete_coords, key_indexes, key_inverse_indexes = sparse_quantize(
            key_coords_aug.contiguous(), return_index=True, return_inverse=True
        )

        sweeps_discrete_coords = []
        sweeps_indexes = []
        sweeps_inverse_indexes = []
        for i, (sweep_coords_aug, sweep_pairing_points, sweep_intensities, sweep_labels) in enumerate(
            zip(sweeps_coords_aug, sweeps_pairing_points, sweeps_intensities, sweeps_labels)
        ):
            sweep_discrete_coords, sweep_indexes, sweep_inverse_indexes = sparse_quantize(
                sweep_coords_aug.contiguous(), return_index=True, return_inverse=True
            )

            sweeps_discrete_coords.append(sweep_discrete_coords)
            sweeps_indexes.append(sweep_indexes)
            sweeps_inverse_indexes.append(sweep_inverse_indexes)

        key_pairing_points = key_inverse_indexes[key_pairing_points]

        key_unique_feats = key_intensity[key_indexes]
        key_labels = key_labels[key_indexes.numpy()]

        for i, (
            sweep_labels,
            sweep_indexes,
            sweep_intensities,
            sweep_discrete_coords,
            sweep_pairing_points,
            sweep_inverse_indexes,
        ) in enumerate(
            zip(
                sweeps_labels,
                sweeps_indexes,
                sweeps_intensities,
                sweeps_discrete_coords,
                sweeps_pairing_points,
                sweeps_inverse_indexes,
            )
        ):
            sweeps_pairing_points[i] = sweep_inverse_indexes[sweep_pairing_points]
            sweeps_intensities[i] = sweep_intensities[sweep_indexes]
            sweeps_labels[i] = sweep_labels[sweep_indexes.numpy()]

            sweep_discrete_coords = torch.cat(
                (
                    torch.zeros(sweep_discrete_coords.shape[0], 1, dtype=torch.int32),
                    sweep_discrete_coords,
                ),
                1,
            )

            sweeps_discrete_coords[i] = sweep_discrete_coords

        key_discrete_coords = torch.cat(
            (
                torch.zeros(key_discrete_coords.shape[0], 1, dtype=torch.int32),
                key_discrete_coords,
            ),
            1,
        )

        return (
            key_discrete_coords,
            key_unique_feats,
            key_images,
            key_pairing_points,
            key_pairing_images,
            key_inverse_indexes,
            key_superpixels,
            key_pairing_labels,
            key_labels,
            sweeps_discrete_coords,
            sweeps_intensities,
            sweeps_images,
            sweeps_pairing_points,
            sweeps_pairing_images,
            sweeps_inverse_indexes,
            sweeps_superpixels,
            sweeps_pairing_labels,
            sweeps_labels,
        )
