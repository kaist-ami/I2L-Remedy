# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""Original superpixel averaging and point/region matching for the ACCV run."""

import torch


def region_means(features, regions, count):
    """Average features within each region without a second normalization."""
    columns = torch.arange(regions.numel(), device=regions.device)
    membership = torch.sparse_coo_tensor(
        torch.stack((regions, columns)),
        torch.ones_like(regions, dtype=torch.float32),
        (count, regions.numel()),
    )
    sizes = torch.sparse.sum(membership, 1).to_dense()
    return (membership @ features) / (sizes[:, None] + 1e-6)


def pool_groups(batch, output_points, output_images, config, groups):
    """Yield matching LiDAR and image regions for each independent InfoNCE loss."""
    labels = batch["pairing_labels"]
    sweep = batch["is_syncs"] == 0
    keep = labels != 1  # Ego vehicle.
    if config["unlabel_reject"]:
        keep &= ~(sweep & (labels == 2))
    if config["moving_reject"]:
        keep &= ~(sweep & (labels >= 1000))
    if config["ground_reject"]:
        keep &= labels != 0

    # SLIC may return more regions than its requested count.
    stride = max(config["superpixel_size"], batch["region_count"])
    offsets = torch.arange(len(output_images), device=output_images.device) * stride
    regions = batch["superpixels"] + offsets[:, None, None]
    count = len(output_images) * stride
    points = batch["pairing_points"][keep].long()
    pixels = tuple(batch["pairing_images"][keep].T.long())
    k = region_means(output_points[points], regions[pixels], count)
    images = output_images.permute(0, 2, 3, 1).flatten(0, 2)
    q = region_means(images, regions.flatten(), count)

    # Interleave complete pairs by sampler rank before filtering empty regions.
    pairs = batch["pair_count"]
    if not pairs or pairs % groups or len(output_images) % pairs:
        raise ValueError("Expected equally sized groups of complete pairs")
    k = k.view(pairs, -1, k.shape[-1])
    q = q.view(pairs, -1, q.shape[-1])
    for lane in range(groups):
        keys, queries = k[lane::groups], q[lane::groups]
        visible = torch.where(keys[:, :, 0] != 0)
        if not len(visible[0]):
            raise ValueError("No visible point / superpixel pairs in group")
        yield keys[visible], queries[visible]
