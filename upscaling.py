#!/usr/bin/env python3

from convnext import ConvNeXt, convnext_sizes
from pathlib import Path
import torch as T
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms.v2.functional import resize
from ziploader import ZipNacala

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


class model_baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = load_convnext()

    def forward(self, x):
        return self.model.features(x)


class model_smaller_receptive_field():
    def __init__(self, scaling = 2):
        super().__init__()
        # - Downscale the kernel, keep the stride.
        #   Equiv. Upscale input by N times, increase stride by N times
        model = load_convnext()
        model.downsample_layers[0][0].stride = 4 * scaling
        self.model = model
        self.scaler = nn.UpsamplingBilinear2d(scale_factor=scaling)

    def forward(self, x):
        return self.model.features(x)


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


class ConvProbe(nn.Module):
    def __init__(self, embedding_dim=768, target_dim=5):
        super().__init__()
        self.encoder = nn.Conv2d(embedding_dim, target_dim, 1)

    def forward(self, embedding, target_shape = (512, 512)):
        embedding = resize(embedding, target_shape)
        prediction = self.encoder(embedding)
        return prediction


feature_model = model_baseline().to(device)
probing_model = ConvProbe().to(device)
loss_fn = nn.CrossEntropyLoss()
dataloader = DataLoader(
    ZipNacala(), batch_size=64, shuffle=True, num_workers=4, pin_memory=True
)
optimizer = torch.optim.AdamW(probing_model.parameters())

probing_model.train()

for X, y in dataloader:
    X = X.to(torch.float32) / 255
    y = y.to(torch.long)

    with torch.no_grad():
        embedding = feature_model(X)

    prediction = probing_model(embedding)

    loss = loss_fn(prediction, y)
    loss.backward()

    optimizer.step()
    optimizer.zero_grad()
