"""Small CPU checks for the cache, paired batching, pooling and SLidR loss."""

import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from dataloader_nuscenes_ours import minkunet_collate_pair_fn
from pairing import correct_motion, load_pair
from pooling import pool_pairs
from run import add_slidr, read_config


def example():
    def scan():
        return (
            torch.tensor([[0, 2, 3, 4], [0, 1, 0, 0]], dtype=torch.int),
            torch.tensor([[0.5], [0.2]]),
            torch.zeros(1, 3, 1, 3),
            torch.tensor([0, 1, 0]),
            np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2]]),
            torch.tensor([0, 1]),
            torch.tensor([[[0, 0, 1]]], dtype=torch.uint8),
            np.array([3, 1004, 1]),
            np.array([3, 1004]),
        )

    return scan() + tuple([value] for value in scan())


def check_backbones(config):
    """Exercise the actual sparse encoder and MoCo decoder without nuScenes."""
    from run import pretrain

    torch.manual_seed(4)
    config.update(num_gpus=1, smoke=True)
    model, _ = pretrain(config)
    model.log = lambda *args, **kwargs: None  # no Lightning trainer in this test
    batch = minkunet_collate_pair_fn([example(), example()])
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slidr", type=Path, required=True)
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
        motion = {"q": [None, [0, 0, 0, 1]], "t": [None, [1, 2, 3]], "labels": np.array([0, 1004])}
        for directory, data in (
            ("chunk_tokens_0_5_10sweeps_v2", [key, sweep]),
            ("chunk_labels_0_5_compressed_10sweeps_v2", [[{"labels": np.array([0])}, motion], True]),
        ):
            (root / directory).mkdir()
            with (root / directory / "key.pkl").open("wb") as f:
                pickle.dump(data, f)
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
        config = configs["pretrain"]
        if args.backbones:
            check_backbones(config)
    batch = minkunet_collate_pair_fn([example(), example()])
    assert batch["sinput_C"][:, 0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert batch["pairing_images"][:, 0].tolist() == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
    assert batch["pairing_points"].tolist() == [0, 1, 0, 2, 3, 2, 4, 5, 4, 6, 7, 6]
    points = torch.arange(1.0, 17.0).view(8, 2).requires_grad_()
    pixels = torch.arange(1.0, 25.0).view(4, 2, 1, 3).requires_grad_()
    k, q = pool_pairs(batch, points, pixels, config)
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
