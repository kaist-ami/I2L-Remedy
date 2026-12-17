"""Core spatial and temporal remedies for image-to-LiDAR distillation."""

import torch
from torch.nn import functional as F


def cartesian_voxels(xyz, voxel_size=0.05):
    """Quantize one sweep in meters. Return voxel XYZ, representative and inverse IDs."""
    if xyz.ndim != 2 or xyz.shape[1] != 3 or voxel_size <= 0:
        raise ValueError("expected [N, 3] coordinates and a positive voxel size")
    cells = torch.floor(xyz / voxel_size).long()
    voxels, inverse = torch.unique(cells, dim=0, return_inverse=True)
    # Use the first point's input features for each occupied cell.
    first = inverse.new_full((len(voxels),), len(xyz))
    first.scatter_reduce_(0, inverse, torch.arange(len(xyz), device=xyz.device), "amin")
    return voxels, first, inverse


def _transform(xyz, pose):
    """Apply one rigid transform or a separate transform for each point."""
    return (pose[..., :3, :3] @ xyz[..., None]).squeeze(-1) + pose[..., :3, 3]


def project_matches(xyz, lidar_to_world, world_to_camera, intrinsics, image_size,
                    motion=None, min_depth=1.0):
    """Return raw point IDs and (row, column) pairs for a target camera.

    Poses are 4x4, intrinsics are 3x3. For a non-key sweep, motion is a
    per-point [N, 4, 4] world-frame transform to keyframe time (identity for
    static points). Motion changes the matches, not the encoder input.
    """
    height, width = image_size
    world = _transform(xyz, lidar_to_world)
    if motion is not None:
        world = _transform(world, motion)
    camera = _transform(world, world_to_camera)
    ids = torch.where(camera[:, 2] > min_depth)[0]
    projected = camera[ids] @ intrinsics.T
    u, v = (projected[:, :2] / projected[:, 2:]).unbind(1)
    visible = (u > 0) & (u < width - 1) & (v > 0) & (v < height - 1)
    pixels = torch.stack((v[visible], u[visible]), dim=1).round().long()
    return ids[visible], pixels


def _pool(features, groups, counts):
    sums = features.new_zeros((len(counts), features.size(1)))
    sums.index_add_(0, groups, features)
    return sums / counts.clamp_min(1).to(features.dtype)[:, None]


def superpixel_loss(voxels, images, segments, matches, temperature=0.07):
    """Contrast 3D regions against 2D superpixels, using 3D features as queries.

    voxels: [V, C] encoded features across sweeps; images: [B, C, H, W].
    segments: [B, H, W] integer superpixel maps. IDs may repeat across images.
    matches: [M, 4] rows of (image, global voxel index, row, column).
    """
    if temperature <= 0 or voxels.ndim != 2 or images.ndim != 4:
        raise ValueError("expected positive temperature, [V,C] and [B,C,H,W] features")
    b, c, h, w = images.shape
    if segments.shape != (b, h, w) or voxels.shape[1] != c:
        raise ValueError("superpixel maps or feature channels do not match")
    if matches.ndim != 2 or matches.size(1) != 4 or not len(matches):
        raise ValueError("expected nonempty matches of shape [M, 4]")
    if matches.dtype not in (torch.int32, torch.int64):
        raise TypeError("matches must be integer indices")
    if ((matches < 0) | (matches >= matches.new_tensor([b, len(voxels), h, w]))).any():
        raise IndexError("invalid image, voxel or pixel index")

    # Pool all image pixels, but only the LiDAR features with a valid projection.
    labels = segments.long()
    labels = labels - labels.min()
    offsets = torch.arange(b, device=labels.device) * (labels.max() + 1)
    _, groups, counts = torch.unique(labels + offsets[:, None, None],
                                     return_inverse=True, return_counts=True)
    image, voxel, row, col = matches.unbind(1)
    point_groups = groups[image, row, col]
    hits = torch.bincount(point_groups, minlength=len(counts))
    valid = hits > 0
    if valid.sum() < 2:
        raise ValueError("contrastive learning needs at least two matched superpixels")

    point_features = F.normalize(voxels, dim=1)[voxel]
    pixel_features = F.normalize(images, dim=1).permute(0, 2, 3, 1).reshape(-1, c)
    queries = _pool(point_features, point_groups, hits)[valid]
    keys = _pool(pixel_features, groups.flatten(), counts)[valid]
    scores = (queries @ keys.T) / temperature
    return F.cross_entropy(scores, torch.arange(len(scores), device=scores.device))
