#!/usr/bin/env python3

from torchvision.models import convnext_tiny
from torchvision.transforms.v2.functional import resize
import torch.nn.functional as F
import torch.nn as nn
import torch as T
from convnext import ConvNeXt, convnext_sizes

from pathlib import Path

def smooth_kernel(kernel):
    n, c, w, h = kernel.shape
    k = T.tensor([0.5,1,0.5])
    k = T.outer(k, k)[None]
    k = T.stack([k] * c)
    new_kernel = F.conv2d(F.pad(kernel, (2,2,2,2)), k, stride=(2,2), groups = c)
    return new_kernel

def exact_upscale_2(img):
    c, w, h = img.shape
    res = T.zeros((c,w*2, h*2))
    res[:, ::2, ::2] = img
    k = T.tensor([0.5,1,0.5])
    k = T.outer(k, k)[None]
    k = T.stack([k] * c)
    return F.conv2d(res, k, padding=(1,1), groups=c)

def replace_stem(model, n=1):
    layer = model.downsample_layers[0][0]
    sw = dict(layer.named_parameters())["weight"]
    for _ in range(n):
        sw = smooth_kernel(sw)

    _, _, kw, _ = sw.shape
    h = 2**(2-n)
    layer = nn.Conv2d(3, 96, kernel_size=(kw,kw), stride=(h,h), bias=False)
    layer.load_state_dict = {"weight": sw}
    model.downsample_layers[0][0] = nn.Sequential(nn.ZeroPad2d((0,1,0,1)), layer)

def _():
    model = ConvNeXt(**convnext_sizes["tiny"])
    state = T.load(Path("./dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"), map_location=T.device("cpu"))
    model.load_state_dict(state)

    x = T.rand((1,3,256,256))
    r1 = model.features(exact_upscale_2(x[0])[None])
    for (i,j) in [(0,0),(1,1),(2,1),(3,1)]:
        print(model.downsample_layers[i][j])

    replace_stem(model, n=1)
    r2 = model.features(x)
    for (i,j) in [(0,0),(1,1),(2,1),(3,1)]:
        print(model.downsample_layers[i][j])

    r = (r1-r2)
    print(r.mean(), r.std(), r)

def _simple():
    model = nn.Conv2d(1, 1, (2,2), stride=(2,2), bias=False)

    x = T.rand((1,1,6,6))
    r1 = model(exact_upscale_2(x[0])[None])

    sw = dict(model.named_parameters())["weight"]
    sw = smooth_kernel(sw.detach())
    layer = nn.Conv2d(1, 1, kernel_size=(3,3), stride=(1,1), bias=False)
    layer.load_state_dict = {"weight": sw}
    model = nn.Sequential(nn.ZeroPad2d((0,1,0,1)), layer)
    r2 = model(x)

    print(
        x[0,0].detach(), "\n",
        r1[0,0].detach(), "\n",
        r2[0,0].detach()
    )

# Predict wiht model.features() for torchvision.models.convnext_tiny
# dinov3.ConvNeXt is no interface to do larger patches.

n = 2
k = T.tensor([0.5,1,0.5])
k = T.outer(k, k).unsqueeze(0)
k = T.stack([k] * n)
