# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
import os

import MinkowskiEngine as ME
import pytorch_lightning as pl
import torch
from pretrain.criterion import NCELoss
from pytorch_lightning.utilities import rank_zero_only
from torch import optim

from pooling import pool_pairs


class LightningPretrain(pl.LightningModule):
    def __init__(self, model_points, model_images, config):
        super().__init__()

        self.model_points = model_points
        self.model_images = model_images
        self._config = config

        self.num_epochs = config["num_epochs"]
        self.epoch = 0
        self.criterion = NCELoss(temperature=config["NCE_temperature"])
        self.working_dir = config["working_dir"]

    def configure_optimizers(self):
        optimizer = optim.SGD(
            list(self.model_points.parameters()) + list(self.model_images.parameters()),
            lr=self._config["lr"],
            momentum=self._config["sgd_momentum"],
            dampening=self._config["sgd_dampening"],
            weight_decay=self._config["weight_decay"],
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, self.num_epochs)
        return [optimizer], [scheduler]

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer, optimizer_idx):
        optimizer.zero_grad(set_to_none=True)

    def _step(self, batch, training):
        sparse_input = ME.SparseTensor(batch["sinput_F"], batch["sinput_C"])
        output_points = self.model_points(sparse_input).F
        self.model_images.eval()
        self.model_images.decoder.train(training)
        output_images = self.model_images(batch["input_I"])
        k, q = pool_pairs(batch, output_points, output_images, self._config)
        loss = self.criterion(k, q)
        self.log(
            "train_loss" if training else "val_loss",
            loss,
            on_step=training,
            on_epoch=True,
            prog_bar=True,
            logger=False,
            sync_dist=not training,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, True)

    def validation_step(self, batch, batch_idx):
        return self._step(batch, False)

    def training_epoch_end(self, outputs):
        if self._config["smoke"]:
            return
        self.epoch = self.current_epoch + 1
        if self.epoch % 10 == 0:
            self.save(f"{self.epoch}_model.pt")
        if self.epoch == self.num_epochs:
            self.save()

    @rank_zero_only
    def save(self, name="model.pt"):
        path = os.path.join(self.working_dir, name)
        torch.save(
            {
                "model_points": self.model_points.state_dict(),
                "model_images": self.model_images.state_dict(),
                "epoch": self.epoch,
                "config": self._config,
            },
            path,
        )
