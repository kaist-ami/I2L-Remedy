# Adapted for I2L-Remedy from SLidR (Copyright 2021 Valeo).
# Modified for paired sweeps and the ACCV training recipe; see LICENSE-SLidR.
"""Augment a scan and its (point, camera, row, column, label) matches."""

import random

import numpy as np
import torch
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms.functional import hflip, resize, resized_crop


def drop_cuboid(xyz, intensity, matches, cameras):
    """Keep the original scan if a camera would lose too many matches."""
    half = (xyz.max(0).values - xyz.min(0).values) * (np.random.random() * 0.2) / 2
    center = xyz[np.random.choice(len(xyz))]
    inside = ((xyz < center + half) & (xyz > center - half)).all(dim=1)
    keep = ~inside
    selected = matches[keep.numpy()[matches[:, 0]]]
    if np.bincount(selected[:, 1], minlength=cameras).min() < 1024:
        return xyz, intensity, matches
    selected[:, 0] = np.cumsum(keep.numpy())[selected[:, 0]] - 1
    return xyz[keep], intensity[keep], selected


def crop(image, mask, matches, size, ratio):
    """Retry a random crop up to 32 times. Validation uses a full resize."""
    if ratio is None:
        h, w = image.shape[-2:]
        pixels = matches[:, 2:4] * (size[0] / h, size[1] / w)
        matches[:, 2:4] = np.clip(np.rint(pixels), 0, np.array(size) - 1)
        return resize(image, size), resize(mask, size, InterpolationMode.NEAREST), matches

    for _ in range(32):
        top, left, h, w = RandomResizedCrop.get_params(image, (0.3, 1.0), ratio)
        pixels = np.rint((matches[:, 2:4] - (top, left)) * (size[0] / h, size[1] / w))
        keep = ((pixels >= 0) & (pixels < size)).all(axis=1)
        if not len(keep) or keep.sum() > 1024 or keep.mean() >= 0.5:
            selected = matches[keep]
            selected[:, 2:4] = pixels[keep]
            return (
                resized_crop(image, top, left, h, w, size),
                resized_crop(mask, top, left, h, w, size, InterpolationMode.NEAREST),
                selected,
            )
    raise RuntimeError("Cannot crop a camera with enough projected correspondences")


def augment_views(images, masks, matches, size, ratio, flip):
    views, segments, rows = [], [], []
    for camera, (image, mask) in enumerate(zip(images, masks)):
        selected = matches[matches[:, 1] == camera]
        view, segment, selected = crop(image, mask.unsqueeze(0), selected, size, ratio)
        views.append(view)
        segments.append(segment)
        rows.append(selected)
    if flip:
        for i in range(len(views)):
            if random.random() < 0.5:
                views[i] = hflip(views[i])
                segments[i] = hflip(segments[i])
                rows[i][:, 3] = size[1] - 1 - rows[i][:, 3]
    return torch.stack(views), torch.cat(segments), np.concatenate(rows)
