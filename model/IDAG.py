"""
@author: nghiant
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def residual_stack(z, x, scale=2):
    _,_,h,w = z.size()
    y = torch.repeat_interleave(torch.repeat_interleave(x,scale,dim=2),scale,dim=3)
    for ih in range(scale):
        for iw in range(scale):
            y[:,:,ih:h*scale:scale, iw:w*scale:scale] += z[:,ih*scale+iw:ih*scale+iw+1,:,:]
    return y

class IDAG(nn.Module):
    def __init__(self, f, n, s):
        super(IDAG, self).__init__()

        self.scale = s

        self.conv = nn.ModuleList()

        self.conv.append(nn.Conv2d(  1, 2*f, 3, 1, 1))
        self.conv.append(nn.Conv2d(2*f,   f, 1, 1, 0))
        for _ in range(n):
            self.conv.append(nn.Conv2d(f, f, 3, 1, 1))
        self.conv.append(nn.Conv2d(  f, 2*f, 1, 1, 0))

        self.conv.append(nn.Conv2d(2*f, s*s, 3, 1, 1))
        
        # init_network:
        for layer in self.conv:
            layer.bias.data.fill_(0.01)
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, x):
        z = x
        for i in range(len(self.conv)-1):
            z = F.relu(self.conv[i](z))

        z = self.conv[-1](z)
        
        y = residual_stack(z, x, self.scale)
        return y

    #TODO: remove this later
    def save_dn_module(self, file_prefix):
        I = list(range(len(self.conv)))
        T = list(range(len(self.conv)))

        for i, t in zip(I, T):
            file_name = file_prefix + str(t)
            with open(file_name, "w") as f:
                bias = self.conv[i].bias.data.numpy()
                weight = self.conv[i].weight.data.numpy().flatten()
                data = np.concatenate((bias, weight))
                data.tofile(f)

def idag_m1():
    return IDAG(16, 4, 2)

def idag_m2():
    return IDAG(24, 4, 2)

def idag_m3():
    return IDAG(32, 4, 2)