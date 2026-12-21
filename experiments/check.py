"""CPU checks for paired-sweep training and nuScenes segmentation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from checkpoints import save_checkpoint
from evaluate import point_confusions, protocol, summarize
from paired_data import FourGroupSampler, PairedScans, Scan, collate
from pairing import correct_motion, load_pair
from pooling import pool_groups
from run import SLIDR, add_slidr, load_checkpoint, load_encoder, read_config


def example():
    def scan():
        return Scan(
            coords=torch.tensor([[0, 2, 3, 4], [0, 1, 0, 0]], dtype=torch.int),
            features=torch.tensor([[0.5], [0.2]]),
            images=torch.zeros(1, 3, 1, 3),
            masks=torch.tensor([[[0, 0, 1]]], dtype=torch.uint8),
            points=torch.tensor([0, 1, 0]),
            pixels=torch.tensor([[0, 0, 0], [0, 0, 1], [0, 0, 2]]),
            labels=torch.tensor([3, 1004, 1]),
        )

    return scan(), scan()


def check_groups(config, criterion):
    from torch.utils.data.distributed import DistributedSampler

    for size, shuffle in ((24109, True), (4021, False)):
        data = range(size)
        for devices in (1, 2):
            for rank in range(devices):
                sampler = FourGroupSampler(data, devices, shuffle, rank)
                sampler.set_epoch(3)
                rows = list(sampler)
                lanes = 4 // devices
                for lane in range(lanes):
                    ref = DistributedSampler(data, 4, rank + lane * devices, shuffle, seed=sampler.seed)
                    ref.set_epoch(3)
                    assert rows[lane::lanes] == list(ref)

    torch.manual_seed(7)
    for count in (16, 8):
        points = torch.randn(count, 4, 3, requires_grad=True)
        images = torch.randn(count, 2, 3, 1, 3, requires_grad=True)
        samples = [example() for _ in range(count)]
        for sample in samples[::4]:
            sample[0].labels[2] = 0  # Unequal numbers of visible regions per group.
        for devices in (4, 2, 1):
            losses = []
            for rank in range(devices):
                batch = collate(samples[rank::devices])
                p = points[rank::devices].reshape(-1, 3)
                im = images[rank::devices].reshape(-1, 3, 1, 3)
                groups = pool_groups(batch, p, im, config, 4 // devices)
                losses.append(torch.stack([criterion(k, q) for k, q in groups]).mean())
            loss = torch.stack(losses).mean()
            result = (loss.detach(), *torch.autograd.grad(loss, (points, images)))
            if devices == 4:
                reference = result
            else:
                for actual, expected in zip(result, reference):
                    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
    print("Passed: four-group sampling, InfoNCE and gradients on 1, 2 and 4 logical devices")


def check_backbones(config):
    """Exercise the actual sparse encoder and MoCo decoder without nuScenes."""
    from run import pretrain

    torch.manual_seed(4)
    config = dict(config, num_gpus=1, batch_size=2, contrastive_groups=1, pairs_per_group=2, smoke=True)
    model, _ = pretrain(config)
    model.log = lambda *args, **kwargs: None  # no Lightning trainer in this test
    batch = collate([example(), example()])
    # Use varied voxels so sparse BatchNorm has enough support at every scale.
    count = 2048
    rng = np.random.default_rng(7)
    coords = []
    for scan in range(4):
        flat = rng.choice(128**3, size=count, replace=False)
        xyz = np.unravel_index(flat, (128, 128, 128))
        coords.append(np.column_stack([np.full(count, scan), *xyz]))
    batch["sinput_C"] = torch.tensor(np.vstack(coords), dtype=torch.int32)
    batch["sinput_F"] = torch.rand(4 * count, 1)
    batch["pairing_points"] = torch.tensor([i*count+j for i in range(4) for j in (0, 1, 2)])
    batch["input_I"] = torch.rand(4, 3, 64, 64)
    batch["superpixels"] = torch.zeros(4, 64, 64, dtype=torch.int32)
    batch["superpixels"][:, :, 2:] = 1
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    for net in (model.model_points, model.model_images.decoder):
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)
    print("Passed: sparse encoder and MoCo decoder CPU forward/backward")


def check_data(config, root):
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-trainval", dataroot=str(root.resolve()), verbose=False)
    data = PairedScans(nusc, "train", config)
    if len(data) != 28130:
        raise ValueError(f"Expected 28,130 training keyframes; got {len(data)}")
    batch = collate([data[0]])
    points = batch["pairing_points"].long()
    cameras, y, x = batch["pairing_images"].long().T
    n, _, h, w = batch["input_I"].shape
    assert points.numel() == cameras.numel() > 0
    assert 0 <= points.min() and points.max() < len(batch["sinput_C"])
    assert set(batch["sinput_C"][points, 0].tolist()) == {0, 1}
    assert n == 12 and batch["superpixels"].shape == (n, h, w)
    assert 0 <= cameras.min() and cameras.max() < n
    assert 0 <= y.min() and y.max() < h and 0 <= x.min() and x.max() < w
    print("Passed: first real keyframe/sweep pair, PPM, SLIC, voxelization and projections")


def check_transfer(configs, path):
    model = torch.nn.Module()
    model.trunk = torch.nn.Linear(3, 4)
    model.final = torch.nn.Linear(4, 17)
    head = model.final.weight.clone()
    state = {k: torch.ones_like(v) for k, v in model.state_dict().items()}
    state["final.weight"] = torch.zeros(64, 4)
    torch.save({"model_points": state, "config": configs["pretrain"]}, path)
    load_encoder(model, load_checkpoint(path), configs["linear"])
    assert torch.all(model.trunk.weight == 1) and torch.equal(model.final.weight, head)
    for stage, cfg in configs.items():
        save_checkpoint(path, cfg, model_points=state, epoch=cfg["num_epochs"])
        saved = load_checkpoint(path)
        assert "root" in cfg and "working_dir" in cfg
        assert saved["config"] == {k: v for k, v in cfg.items() if k not in ("root", "working_dir")}
        if stage == "pretrain":
            load_encoder(model, saved, configs["linear"])
        else:
            assert protocol(saved["config"], saved["epoch"]) == stage
    del state["trunk.bias"]
    try:
        load_encoder(model, {"model_points": state}, configs["linear"])
    except RuntimeError:
        return
    raise AssertionError("Accepted an incomplete point encoder")


def check_evaluation(configs):
    for stage in ("linear", "finetune"):
        assert protocol(configs[stage]) == stage
        final_epoch = configs[stage]["num_epochs"]
        assert protocol(configs[stage], final_epoch) == stage
        try:
            protocol(configs[stage], final_epoch - 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted an intermediate checkpoint")
    for config in (configs["pretrain"], dict(configs["linear"], smoke=True),
                   dict(configs["finetune"], dataset_skip_step=1)):
        try:
            protocol(config)
        except ValueError:
            continue
        raise AssertionError("Accepted an incompatible checkpoint")

    # Two frames, one repeated voxel, one ignored label and one 2 -> 3 error.
    predicted = [1, 2, 3, *range(3, 17)]
    logits = torch.zeros(len(predicted), 17)
    logits[:, 0] = 2
    logits[torch.arange(len(predicted)), predicted] = 1
    batch = {
        "len_batch": [2, 15],
        "inverse_indexes": [torch.tensor([1, 0, 0, 1], dtype=torch.int32), torch.arange(15)],
        "evaluation_labels": [torch.tensor([0, 1, 1, 2]), torch.arange(2, 17)],
    }
    matrices = point_confusions(logits, batch)
    hist, allow_void = matrices
    assert hist.sum() == 19 and hist[1, 1] == 2 and hist[2, 3] == 1
    assert allow_void[:, 0].sum() == 19
    result = summarize(matrices, "linear")
    assert result["val_miou_percent"] == 93.75 and result["difference_pp"] == 48.55
    assert result["diagnostic_allow_void"] == 0
    logits[:, 0] = -1
    primary, diagnostic = point_confusions(logits, batch)
    assert torch.equal(primary, diagnostic)
    print("Passed: segmentation recipes, raw-point validation and both mIoU conventions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slidr", type=Path, default=SLIDR)
    parser.add_argument("--root", type=Path, help="also load the first prepared train pair on CPU")
    parser.add_argument("--backbones", action="store_true",
                        help="also run the real CPU backbones; needs the training stack and MoCo")
    args = parser.parse_args()
    add_slidr(args.slidr)
    if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
        torch.sparse.check_sparse_tensor_invariants.enable()
    from pretrain.criterion import NCELoss

    with TemporaryDirectory() as temp:
        root = Path(temp)
        key = {"token": "key", "filename": "samples/LIDAR_TOP/key.pcd.bin"}
        sweep = {"token": "sweep", "filename": "sweeps/LIDAR_TOP/sweep.pcd.bin"}
        cache = root / "ppm_v1"
        cache.mkdir()
        meta = json.dumps(["key", sweep, 1]).encode()
        np.savez_compressed(
            cache / "key.npz",
            meta=np.frombuffer(meta, dtype=np.uint8),
            labels=np.array([0, 0, 1004], dtype=np.uint16),
            motion=np.array([[1004, 0, 0, 0, 1, 1, 2, 3]], dtype=np.float64),
        )
        frame, _, annotations = load_pair(root, key)
        assert frame == sweep
        points = np.array([[1.0, 2.0], [0.0, 3.0], [0.0, 0.0], [0.0, 0.5]])
        corrected = correct_motion(points, annotations)
        np.testing.assert_allclose(corrected[:, 0], points[:, 0])
        np.testing.assert_allclose(corrected[:, 1], [-1.0, -1.0, 3.0, 0.5])
        assert points[0, 1] == 2
        configs = {}
        for stage in ("pretrain", "linear", "finetune"):
            configs[stage] = read_config(
                SimpleNamespace(
                    stage=stage,
                    root=root,
                    output=root,
                    cfg=None,
                    epochs=None,
                    gpus=None,
                    workers=None,
                    batch_size=None,
                )
            )
        assert configs["linear"]["freeze_layers"] and not configs["finetune"]["freeze_layers"]
        check_transfer(configs, root / "encoder.pt")
        check_evaluation(configs)
        config = configs["pretrain"]
        check_groups(config, NCELoss(config["NCE_temperature"]))
        if args.root:
            check_data(config, args.root)
        if args.backbones:
            check_backbones(config)
    batch = collate([example(), example()])
    assert batch["sinput_C"][:, 0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert batch["pairing_images"][:, 0].tolist() == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
    assert batch["pairing_points"].tolist() == [0, 1, 0, 2, 3, 2, 4, 5, 4, 6, 7, 6]
    points = torch.arange(1.0, 17.0).view(8, 2).requires_grad_()
    pixels = torch.arange(1.0, 25.0).view(4, 2, 1, 3).requires_grad_()
    k, q = next(pool_groups(batch, points, pixels, config, 1))
    # The third correspondence is ego and must not create a second pair per image.
    assert k.shape == q.shape == (4, 2)
    assert torch.allclose(k, points.reshape(4, 2, 2).mean(1), atol=1e-5)
    assert torch.allclose(q, pixels[:, :, 0, :2].mean(-1), atol=1e-5)
    loss = NCELoss(config["NCE_temperature"])(k, q)
    loss.backward()
    assert torch.isfinite(loss) and points.grad.abs().sum() > 0 and pixels.grad.abs().sum() > 0
    print("Passed: configuration, PPM cache, paired collation, sparse pooling, InfoNCE backward")


if __name__ == "__main__":
    main()
