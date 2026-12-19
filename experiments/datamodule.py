# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""nuScenes data loaders for paired pretraining."""

import numpy as np
import pytorch_lightning as pl
import torch
from nuscenes.nuscenes import NuScenes
from paired_data import FourGroupSampler, PairedScans, collate
from torch.utils.data import DataLoader
from utils.transforms import make_transforms_clouds


def seed_worker(worker_id):
    np.random.seed((torch.initial_seed() // 2**32 + worker_id) % 2**32)


class PretrainDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def setup(self, stage):
        nusc = NuScenes(version="v1.0-trainval", dataroot=self.config["root"], verbose=False)
        transform = make_transforms_clouds(self.config)
        self.train_dataset = PairedScans(nusc, "parametrizing", self.config, transform)
        self.val_dataset = PairedScans(nusc, "verifying", self.config)

    def _loader(self, dataset, train):
        devices = self.config["num_gpus"]
        sampler = None
        if self.config["contrastive_groups"] > devices:
            sampler = FourGroupSampler(dataset, devices, shuffle=train)
        return DataLoader(
            dataset,
            batch_size=self.config["batch_size"] // devices,
            sampler=sampler,
            shuffle=train and sampler is None,
            num_workers=self.config["num_threads"] // devices,
            collate_fn=collate,
            pin_memory=True,
            drop_last=train,
            worker_init_fn=seed_worker,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, train=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, train=False)
