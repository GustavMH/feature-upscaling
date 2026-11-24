#!/usr/bin/env python3

from torchvision.models import convnext_tiny
import torch.nn.functional as F
import torch.nn as nn
import torch as T

def smooth_kernel(kernel):
    n = kernel.shape[1]
    k = T.tensor([0.5,1,0.5])
    k = T.outer(k, k).unsqueeze(0)
    k = T.stack([k] * n)
    return F.conv2d(kernel, k, stride=(2,2), padding=(1,1), groups = n)

#model = convnext_tiny()


layer = model.features[0][0]
w = dict(layer.named_parameters())["weight"]
sw = smooth_kernel(w)
layer.load_state_dict({"weight": sw, "bias": T.zeros(sw.shape[0]) })
layer.stride = (2,2)

for (i,j) in [(0,0),(2,1),(4,1),(6,1)]:
    print(model.features[i][j])
