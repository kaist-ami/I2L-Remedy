# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""Launch the research training path with an unmodified SLidR checkout."""

import argparse
import inspect
import os
import subprocess
import sys
from pathlib import Path

SLIDR = Path(__file__).resolve().parents[1] / "third_party/SLidR"
SLIDR_COMMIT = "7e47b91fd52f5b473650baeff7725b87a6f4f2c1"


def read_config(args):
    import yaml

    file = args.cfg or Path(__file__).parent / "configs" / (args.stage + ".yaml")
    with file.open() as handle:
        cfg = yaml.safe_load(handle)
    for opt, key in (
        ("gpus", "num_gpus"),
        ("workers", "num_threads"),
        ("epochs", "num_epochs"),
        ("batch_size", "batch_size"),
    ):
        value = getattr(args, opt)
        if value is not None:
            cfg[key] = value
    if cfg["num_gpus"] < 1 or cfg["batch_size"] < 1 or cfg["batch_size"] % cfg["num_gpus"]:
        raise ValueError("A positive global batch size divisible by the GPU count is required")
    if cfg["num_threads"] < 0 or cfg["num_epochs"] < 1:
        raise ValueError("Use nonnegative workers and positive epochs")
    if cfg["cylindrical_coordinates"] or cfg["dataset"] != "nuscenes":
        raise ValueError("This recipe is for Cartesian nuScenes experiments")
    if args.stage == "pretrain":
        # Preserve the original rank-local contrastive batches on fewer devices.
        gpus = cfg["num_gpus"]
        groups = 4 if cfg["batch_size"] == 16 and gpus in (1, 2, 4) else gpus
        cfg.update(contrastive_groups=groups, pairs_per_group=cfg["batch_size"] // groups)
        if cfg["model_points"] != "minkunet" or cfg["image_weights"] != "moco_v2":
            raise ValueError("This recipe uses MinkUNet and MoCo v2")
        if cfg["training"] != "parametrize":
            raise ValueError("Pretraining uses the SLidR 600/100 scene split")
        transforms = cfg["transforms_mixed"]
        order = ["DropCuboids", "ResizedCrop", "FlipHorizontal"]
        if not transforms or "ResizedCrop" not in transforms or transforms != [t for t in order if t in transforms]:
            raise ValueError(f"Expected transforms in order: {order}, including ResizedCrop")
    elif cfg["freeze_layers"] != (args.stage == "linear"):
        raise ValueError("The selected config does not match the downstream stage")
    cfg.update(root=str(args.root.resolve()), working_dir=str(args.output.resolve()), datetime="")
    return cfg


def add_slidr(path):
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if commit != SLIDR_COMMIT:
        raise ValueError(f"Expected SLidR revision {SLIDR_COMMIT}, got {commit}")
    sys.path.insert(0, str(path.resolve()))


def pretrain(config):
    from datamodule import PretrainDataModule
    from pretrain.model_builder import make_model
    from trainer import LightningPretrain

    # Upstream resolves this location relative to the launch directory.
    if not Path("weights/moco_v2.pt").is_file():
        raise FileNotFoundError("Place MoCo v2 800-epoch weights at weights/moco_v2.pt (see README)")
    model_points, model_images = make_model(config)
    if config["num_gpus"] > 1:
        import MinkowskiEngine as ME
        from torch import nn

        model_points = ME.MinkowskiSyncBatchNorm.convert_sync_batchnorm(model_points)
        model_images = nn.SyncBatchNorm.convert_sync_batchnorm(model_images)
    return LightningPretrain(model_points, model_images, config), PretrainDataModule(config)


def load_checkpoint(path):
    import torch

    # PyTorch 1.8 predates weights_only. Use trusted local checkpoints only.
    opts = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location="cpu", **opts)


def load_encoder(model, checkpoint, config):
    """Transfer the whole point encoder, keeping only the new classifier."""
    source = checkpoint.get("config")
    if source is not None:
        if source.get("smoke") or source.get("training") != "parametrize":
            raise ValueError("Expected a pretraining checkpoint")
        for key in ("voxel_size", "cylindrical_coordinates"):
            if source[key] != config[key]:
                raise ValueError(f"Pretraining and segmentation differ in {key}")
    encoder = {k: v for k, v in checkpoint["model_points"].items() if not k.startswith("final.")}
    head = {k: v for k, v in model.state_dict().items() if k.startswith("final.")}
    model.load_state_dict({**encoder, **head}, strict=True)


def downstream(config, weights):
    import torch
    from downstream.dataloader_nuscenes import NuScenesDataset
    from downstream.lightning_datamodule import DownstreamDataModule
    from downstream.lightning_trainer import LightningDownstream
    from downstream.model_builder import make_model
    from nuscenes.nuscenes import NuScenes
    from utils.metrics import compute_IoU_from_cmatrix
    from utils.transforms import make_transforms_clouds

    class SegData(DownstreamDataModule):
        def setup(self, stage):
            # Pass one shared instance to bypass upstream's fixed datasets/nuscenes path.
            nusc = NuScenes(version="v1.0-trainval", dataroot=config["root"], verbose=False)
            self.train_dataset = NuScenesDataset(
                "train", config, transforms=make_transforms_clouds(config), cached_nuscenes=nusc
            )
            self.val_dataset = NuScenesDataset("val", config, cached_nuscenes=nusc)
            self.num_workers = config["num_threads"]

    class Segmentation(LightningDownstream):
        def validation_epoch_end(self, outputs):
            # Single GPU: no distributed sampler padding and no all_gather.
            cm = torch.stack([row[1] for row in outputs]).sum(0)
            miou, fw_iou, _ = compute_IoU_from_cmatrix(cm, self.ignore_index)
            self.log("m_IoU", miou, prog_bar=True, logger=False)
            self.log("fw_IoU", fw_iou, prog_bar=True, logger=False)
            self.train_losses.clear()
            self.val_losses.clear()
            print(f"Epoch {self.current_epoch + 1}: val mIoU {100 * miou:.3f}")
            if not config["smoke"] and self.current_epoch + 1 == self._config["num_epochs"]:
                path = Path(self.working_dir) / "model.pt"
                state = {"model_points": self.model.state_dict(), "config": config,
                         "epoch": self.current_epoch + 1}
                torch.save(state, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)

    model = make_model(config)
    load_encoder(model, load_checkpoint(weights), config)
    return Segmentation(model, config), SegData(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pretrain", "linear", "finetune"])
    parser.add_argument("--slidr", type=Path, default=SLIDR, help="Pinned upstream checkout")
    parser.add_argument("--root", type=Path, required=True, help="nuScenes root with v1.0-trainval/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cfg", type=Path, help="Complete stage YAML instead of the included recipe")
    parser.add_argument("--weights", type=Path, help="Pretraining model.pt for downstream tasks")
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--workers", type=int, help="Total loader workers")
    parser.add_argument("--batch-size", type=int, help="Global number of keyframes")
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--smoke", action="store_true", help="One train + validation batch; no checkpoint"
    )
    args = parser.parse_args()

    cfg = read_config(args)
    is_pretrain = args.stage == "pretrain"
    if not is_pretrain and (not args.weights or not args.weights.is_file() or cfg["num_gpus"] != 1):
        parser.error("Linear and fine-tuning runs require --gpus 1 and an existing --weights model.pt")
    if is_pretrain and args.weights:
        parser.error("--weights is for downstream stages only")
    if not (args.root / "v1.0-trainval").is_dir():
        parser.error("--root must point to the nuScenes directory containing v1.0-trainval/")
    if args.output.exists() and any(args.output.glob("*model.pt")):
        parser.error("Choose a new output path to avoid overwriting existing checkpoints")
    add_slidr(args.slidr)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import pytorch_lightning as pl
    import torch
    import yaml
    from pytorch_lightning.plugins import DDPPlugin

    if torch.cuda.device_count() < cfg["num_gpus"]:
        parser.error("Not enough visible CUDA devices for this configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg["smoke"] = args.smoke
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        with (args.output / "config.yaml").open("w") as handle:
            yaml.safe_dump(cfg, handle)
    module, data = pretrain(cfg) if is_pretrain else downstream(cfg, args.weights)
    ddp = {}
    if cfg["num_gpus"] > 1:
        ddp.update(accelerator="ddp", plugins=DDPPlugin(find_unused_parameters=False))
    trainer = pl.Trainer(
        gpus=cfg["num_gpus"],
        max_epochs=cfg["num_epochs"],
        default_root_dir=cfg["working_dir"],
        checkpoint_callback=False,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=5 if is_pretrain and not args.smoke else 1,
        logger=False,
        fast_dev_run=args.smoke,
        **ddp,
    )
    trainer.fit(module, datamodule=data)


if __name__ == "__main__":
    main()
