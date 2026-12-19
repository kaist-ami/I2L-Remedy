# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
import numpy as np
import pytorch_lightning as pl
import torch
from dataloader_nuscenes_ours import (
    FourGroupSampler,
    NuScenesMatchDataset,
    minkunet_collate_pair_fn,
)
from torch.utils.data import DataLoader
from transforms_ours import (
    make_transforms_asymmetrical,
    make_transforms_asymmetrical_val,
)
from utils.transforms import make_transforms_clouds


class PretrainDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config["num_gpus"]:
            self.batch_size = config["batch_size"] // config["num_gpus"]
        else:
            self.batch_size = config["batch_size"]

    def setup(self, stage):
        cloud_transforms_train = make_transforms_clouds(self.config)
        mixed_transforms_train = make_transforms_asymmetrical(self.config)
        cloud_transforms_val = None
        mixed_transforms_val = make_transforms_asymmetrical_val(self.config)
        Dataset = NuScenesMatchDataset
        if self.config["training"] in ("parametrize", "parametrizing"):
            phase_train = "parametrizing"
            phase_val = "verifying"
        elif self.config["training"] == "mini":
            phase_train = "mini_train"
            phase_val = "mini_val"
        else:
            phase_train = "train"
            phase_val = "val"

        self.train_dataset = Dataset(
            phase=phase_train,
            shuffle=True,
            cloud_transforms=cloud_transforms_train,
            mixed_transforms=mixed_transforms_train,
            config=self.config,
        )
        print("Dataset Loaded")
        self.val_dataset = Dataset(
            phase=phase_val,
            shuffle=False,
            cloud_transforms=cloud_transforms_val,
            mixed_transforms=mixed_transforms_val,
            config=self.config,
            cached_nuscenes=self.train_dataset.nusc,
        )

    def _sampler(self, dataset, shuffle):
        if self.config["contrastive_groups"] > self.config["num_gpus"]:
            return FourGroupSampler(dataset, self.config["num_gpus"], shuffle)
        return None

    def train_dataloader(self):

        if self.config["num_gpus"]:
            num_workers = self.config["num_threads"] // self.config["num_gpus"]
        else:
            num_workers = self.config["num_threads"]

        print("num_workers", num_workers)

        sampler = self._sampler(self.train_dataset, shuffle=True)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=num_workers,
            collate_fn=minkunet_collate_pair_fn,
            pin_memory=True,
            drop_last=True,
            worker_init_fn=lambda id: np.random.seed(torch.initial_seed() // 2**32 + id),
        )

    def val_dataloader(self):

        if self.config["num_gpus"]:
            num_workers = self.config["num_threads"] // self.config["num_gpus"]
        else:
            num_workers = self.config["num_threads"]

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            sampler=self._sampler(self.val_dataset, shuffle=False),
            shuffle=False,
            num_workers=num_workers,
            collate_fn=minkunet_collate_pair_fn,
            pin_memory=True,
            drop_last=False,
            worker_init_fn=lambda id: np.random.seed(torch.initial_seed() // 2**32 + id),
        )
