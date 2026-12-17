"""Run a synthetic keyframe + sweep example on CPU."""

import torch
from torch import nn

from i2l_remedy import cartesian_voxels, project_matches, superpixel_loss


def main():
    torch.manual_seed(0)
    key = torch.tensor([[-1., 0., 4.], [1., 0., 4.], [1.01, 0., 4.]])
    sweep = torch.tensor([[-1., 0., 4.], [-0.5, 0., 4.]])
    # Only the second sweep point moves. Its box shifts right by 1.5 m.
    motion = torch.eye(4).repeat(2, 1, 1)
    motion[1, 0, 3] = 1.5
    intrinsics = torch.tensor([[8., 0., 4.], [0., 8., 3.], [0., 0., 1.]])
    image_features = torch.randn(1, 8, 6, 8)
    segments = torch.zeros(1, 6, 8, dtype=torch.long)
    segments[:, :, 4:] = 1  # Two toy superpixels.

    encoder = nn.Linear(3, 8)
    features, matches = [], []
    offset = 0
    for xyz, correction in [(key, None), (sweep, motion)]:
        cells, first, inverse = cartesian_voxels(xyz)
        ids, pixels = project_matches(xyz, torch.eye(4), torch.eye(4),
                                      intrinsics, (6, 8), correction)
        # Keep each sweep's voxel IDs distinct when concatenating features.
        voxel_ids = inverse[ids] + offset
        matches.append(torch.column_stack((torch.zeros_like(ids), voxel_ids, pixels)))
        features.append(encoder(xyz[first]))
        offset += len(cells)

    pairs = torch.cat(matches)
    assert pairs[1, 1] == pairs[2, 1]  # Same keyframe voxel.
    assert pairs[-1, 2:].tolist() == [3, 6]  # Corrected to the right superpixel.
    loss = superpixel_loss(torch.cat(features), image_features, segments, pairs)
    loss.backward()
    assert torch.isfinite(loss) and encoder.weight.grad.norm() > 0
    print(f"{len(pairs)} matches, {offset} voxels, loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
