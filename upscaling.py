#!/usr/bin/env python3

from torchvision.transforms.v2.functional import resize
import torch.nn.functional as F
import torch.nn as nn
import torch as T
from convnext import ConvNeXt, convnext_sizes

from pathlib import Path

device = T.device("cpu")


def load_convnext(
    device=device,
    weights_path=Path("./dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"),
    size="tiny",
):
    model = ConvNeXt(**convnext_sizes[size])
    state = T.load(weights_path, map_location=device)
    model.load_state_dict(state)
    return model


def model_smaller_receptive_field(scaling=2):
    # - Downscale the kernel, keep the stride.
    #   Equiv. Upscale input by N times, increase stride by N times

    model = load_convnext()
    model.downsample_layers[0][0].stride = 4 * scaling
    scaler = nn.UpsamplingBilinear2d(scale_factor=scaling)
    return lambda x: model.features(scaler(x))


def model_denser_features(scaling=2):
    # Denser features:
    # - reduce the stride.

    model = load_convnext()
    model.downsample_layers[0][0].stride = 4 // scaling

    return model.features


def model_small_receptive_field_and_kernel_size(scaling=2):
    # Both: Reduce stride and kernel size.
    # - Equiv. Upscale input by N times

    model = load_convnext()
    scaler = nn.UpsamplingBilinear2d(scale_factor=scaling)
    return lambda x: model.features(scaler(x))
