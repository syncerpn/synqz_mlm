"""
@author: nghiant
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.utils import save_image

import math

def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size//2), bias=bias)

class MeanShift(nn.Conv2d):
    def __init__(self, rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super(MeanShift, self).__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * 255.0 * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False

class ResBlock(nn.Module):
    def __init__(self, n_feats, kernel_size, rescale, bias=True):
        super(ResBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(default_conv(n_feats, n_feats, kernel_size, bias=bias))
            if i == 0:
                m.append(nn.ReLU(True))

        self.body = nn.Sequential(*m)
        self.rescale = rescale

    def forward(self, x):
        res = self.body(x).mul(self.rescale)
        res += x

        return res

class Upsampler(nn.Sequential):
    def __init__(self, scale, n_feats, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(default_conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))

        elif scale == 3:
            m.append(default_conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)

class EDSR(nn.Module):
    def __init__(self, n_resblocks, n_feats, rescale, scale):
        super(EDSR, self).__init__()

        self.scale = scale

        self.sub_mean = MeanShift()
        self.add_mean = MeanShift(sign=1)

        # define head module
        m_head = [default_conv(3, n_feats, 3)]

        # define body module
        m_body = [ResBlock(n_feats, 3, rescale) for _ in range(n_resblocks)]
        m_body.append(default_conv(n_feats, n_feats, 3))

        # define tail module
        m_tail = [
            Upsampler(scale, n_feats),
            default_conv(n_feats, 3, 3)
        ]

        self.head = nn.Sequential(*m_head)
        self.body = nn.Sequential(*m_body)
        self.tail = nn.Sequential(*m_tail)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res += x

        x = self.tail(res)
        x = self.add_mean(x)

        return x

    def post_process(self, x, name="output.png"):
        save_image(x / 255.0, name)


    def load(self, checkpoint, strict=True):
        state_dict = torch.load(checkpoint)
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find("tail") == -1:
                        raise RuntimeError(f"While copying the parameter named '{name}', whose dimensions in the model are {own_state[name].size()} and whose dimensions in the checkpoint are {param.size()}.")
            elif strict:
                if name.find("tail") == -1:
                    raise KeyError(f"unexpected key '{name}' in state_dict")

    def save_dn_module(self, file_prefix):
        for name in self.params_dict:
            param = self.params_dict[name]
            file_name = file_prefix + str(name)
            with open(file_name, "w") as f:
                data = param.data.numpy().flatten()
                data.tofile(f)

def edsr():
    return EDSR(32, 256, 0.1, 2)

def edsr_x3():
    return EDSR(32, 256, 0.1, 3)

def edsr_x4():
    return EDSR(32, 256, 0.1, 4)

def edsr_baseline():
    return EDSR(16, 64, 1.0, 2)

def edsr_baseline_x4():
    return EDSR(16, 64, 1.0, 4)