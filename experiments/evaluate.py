"""Evaluate a final nuScenes segmentation checkpoint without retraining."""

import argparse
import inspect
import json
from pathlib import Path

from run import add_slidr


def protocol(config, epoch=None):
    """Recognize the two released downstream recipes, not the pretraining head."""
    import yaml

    stage = "linear" if config.get("freeze_layers") else "finetune"
    recipe = Path(__file__).parent / "configs" / (stage + ".yaml")
    expected = yaml.safe_load(recipe.read_text())
    for key in ("dataset", "model_n_out", "ignore_index", "freeze_layers", "dataset_skip_step",
                "training", "num_epochs", "voxel_size", "cylindrical_coordinates"):
        if config.get(key) != expected[key]:
            raise ValueError(f"Expected a nuScenes segmentation checkpoint; check {key}")
    if config.get("smoke"):
        raise ValueError("Smoke tests are not evaluation checkpoints")
    # The original SLidR downstream saver writes only config and model_points.
    if epoch is not None and epoch != expected["num_epochs"]:
        raise ValueError(f"Expected final {stage} epoch {expected['num_epochs']}, got {epoch}")
    return stage


def point_confusions(logits, batch):
    """Map the same forward pass to raw points under both SLidR conventions."""
    import torch
    from utils.metrics import confusion_matrix

    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite segmentation logits")
    scores = logits.softmax(1)
    scores[:, 0] = 0
    # Training validation suppresses class 0. Standalone SLidR allows it.
    preds = torch.stack((scores.argmax(1), logits.argmax(1)), dim=1).cpu()
    frames = preds.split(batch["len_batch"])
    points = torch.cat([p[idx.long()] for p, idx in zip(frames, batch["inverse_indexes"])])
    labels = torch.cat(batch["evaluation_labels"]).long()
    return torch.stack([confusion_matrix(choice, labels, 17) for choice in points.T])


def summarize(matrices, stage):
    from utils.metrics import compute_IoU_from_cmatrix

    hist, allow_void = matrices
    if not hist[1:].sum():
        raise ValueError("No labeled validation points")
    miou, _, _ = compute_IoU_from_cmatrix(hist, ignore_index=0)
    diagnostic, _, _ = compute_IoU_from_cmatrix(allow_void, ignore_index=0)
    reference = {"linear": 45.2, "finetune": 42.7}[stage]
    return {
        "stage": stage,
        "val_miou_percent": round(100 * miou, 4),
        "paper_miou_percent": reference,
        "difference_pp": round(100 * miou - reference, 4),
        "diagnostic_allow_void": round(100 * diagnostic, 4),
    }


def evaluate(args):
    import torch
    from downstream.dataloader_nuscenes import NuScenesDataset, custom_collate_fn
    from downstream.model_builder import make_model
    from MinkowskiEngine import SparseTensor
    from nuscenes.nuscenes import NuScenes
    from tqdm import tqdm

    # PyTorch 1.8 predates weights_only. Load only trusted local training outputs.
    opts = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    ckpt = torch.load(args.weights, map_location="cpu", **opts)
    config = ckpt["config"]
    epoch = ckpt.get("epoch")
    stage = protocol(config, epoch)
    model = make_model(config)
    model.load_state_dict(ckpt["model_points"], strict=True)
    model.cuda().eval()

    nusc = NuScenes(version="v1.0-trainval", dataroot=str(args.root), verbose=False)
    val = NuScenesDataset("val", config, cached_nuscenes=nusc)
    if len(val) != 6019:
        raise ValueError(f"Expected 6,019 nuScenes validation keyframes, got {len(val)}")
    loader = torch.utils.data.DataLoader(
        val, batch_size=config["batch_size"], num_workers=args.workers,
        collate_fn=custom_collate_fn, shuffle=False, drop_last=False,
    )
    matrices = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=stage):
            sparse = SparseTensor(batch["sinput_F"].cuda(), batch["sinput_C"].cuda())
            matrices.append(point_confusions(model(sparse).F, batch))
    return {"val_keyframes": len(val), "checkpoint_epoch": epoch,
            **summarize(torch.stack(matrices).sum(0), stage)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slidr", type=Path, required=True, help="Pinned SLidR checkout")
    parser.add_argument("--root", type=Path, required=True, help="nuScenes v1.0-trainval root")
    parser.add_argument("--weights", type=Path, required=True, help="Final linear or finetune model.pt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Optional new JSON file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    add_slidr(args.slidr)
    result = json.dumps(evaluate(args), indent=2, allow_nan=False)
    print(result)
    if args.output:
        with args.output.open("x") as handle:
            print(result, file=handle)


if __name__ == "__main__":
    main()
