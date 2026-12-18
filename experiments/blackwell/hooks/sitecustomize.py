"""Legacy APIs for the pinned sparse model and SLidR only."""
import collections
import collections.abc
from functools import partial

from torchvision.models import resnet
from torchvision.transforms import functional

collections.Sequence = collections.abc.Sequence
resnet.model_urls = {"resnet50": resnet.ResNet50_Weights.IMAGENET1K_V1.url}

# torchvision 0.9 used non-antialiased bilinear resizing for tensors.
functional.resize = partial(functional.resize, antialias=False)
functional.resized_crop = partial(functional.resized_crop, antialias=False)
