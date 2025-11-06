"""
@author: nghiant
"""

import torch.nn as nn
import torch.nn.functional as F

def residual_stack(z, x, scale=2):
    _,_,h,w = z.size()
    y = torch.repeat_interleave(torch.repeat_interleave(x,scale,dim=2),scale,dim=3)
    for ih in range(scale):
        for iw in range(scale):
            y[:,:,ih:h*scale:scale, iw:w*scale:scale] += z[:,ih*scale+iw:ih*scale+iw+1,:,:]
    return y

class SVDSR(nn.Module):
    def __init__(self, n, f, s):
        super(SVDSR, self).__init__()

        self.scale = scale
        
        self.conv = nn.ModuleList()

        self.conv.append(nn.Conv2d(1, f, 3, 1, 1))
        for i in range(n):
            self.conv.append(nn.Conv2d(f, f, 3, 1, 1))
        self.conv.append(nn.Conv2d(f, s*s, 3, 1, 1))

        # init_network:
        for layer in self.conv:
            layer.bias.data.fill_(0.01)
            nn.init.xavier_uniform_(layer.weight)
            
    def forward(self, x):
        z = x
        for i in range(len(self.conv)-1):
            z = F.relu(self.conv[i](z))

        z = self.conv[-1](z)
        
        y = residual_stack(z, x, self.s)
        return y

def svdsr_8_64():
    return SVDSR(8, 64, 2)