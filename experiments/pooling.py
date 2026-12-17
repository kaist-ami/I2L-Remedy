# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""Original superpixel averaging and point/region matching for the ACCV run."""

import torch


def pool_pairs(batch, output_points, output_images, config):
    """Pool point/pixel features with no second normalization after averaging."""
    superpixels = batch["superpixels"]
    # SLIC targets a segment count, but some images can exceed it.
    superpixel_size = max(config["superpixel_size"], batch["region_count"])
    pairing_images = batch["pairing_images"]
    pairing_points = batch["pairing_points"].long()
    pairing_labels = batch["pairing_labels"]
    is_syncs = batch["is_syncs"]

    with torch.no_grad():
        ego_mask = pairing_labels == 1
        unlabel_mask = pairing_labels == 2
        moving_mask = pairing_labels >= 1000
        sync_mask = is_syncs == 1
        ground_mask = pairing_labels == 0

        _mask = ~ego_mask
        if config["unlabel_reject"]:
            _mask = _mask * ~(~sync_mask * unlabel_mask)
        if config["moving_reject"]:
            _mask = _mask * ~(~sync_mask * moving_mask)
        if config["ground_reject"]:
            _mask = _mask * ~ground_mask

        pairing_images = pairing_images[_mask]
        pairing_points = pairing_points[_mask]
    superpixels = (
        torch.arange(
            0,
            output_images.shape[0] * superpixel_size,
            superpixel_size,
            device=output_images.device,
        )[:, None, None]
        + superpixels
    )

    m = tuple(pairing_images.T.long())

    superpixels_I = superpixels.flatten()
    idx_P = torch.arange(pairing_points.shape[0], device=superpixels.device)
    total_pixels = superpixels_I.shape[0]
    idx_I = torch.arange(total_pixels, device=superpixels.device)

    with torch.no_grad():
        one_hot_P = torch.sparse_coo_tensor(
            torch.stack((superpixels[m], idx_P), dim=0),
            torch.ones(pairing_points.shape[0], device=superpixels.device),
            (superpixels.shape[0] * superpixel_size, pairing_points.shape[0]),
        )

        one_hot_I = torch.sparse_coo_tensor(
            torch.stack((superpixels_I, idx_I), dim=0),
            torch.ones(total_pixels, device=superpixels.device),
            (superpixels.shape[0] * superpixel_size, total_pixels),
        )

    k = one_hot_P @ output_points[pairing_points]
    k = k / (torch.sparse.sum(one_hot_P, 1).to_dense()[:, None] + 1e-6)  # feature averaging
    q = one_hot_I @ output_images.permute(0, 2, 3, 1).flatten(0, 2)
    q = q / (torch.sparse.sum(one_hot_I, 1).to_dense()[:, None] + 1e-6)

    mask = torch.where(k[:, 0] != 0)
    k = k[mask]
    q = q[mask]

    if not len(k):
        raise ValueError("No visible point / superpixel pairs after masking")
    return k, q
