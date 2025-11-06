import torch
import torch.nn.functional as F
import math
import types

class AUniformFloat:
    def __init__(self, module, name, args):
        # args parsing
        nbit, scale = args
        nbit = int(nbit)
        scale = float(scale)

        self.scale = scale

        self.module = module
        self.name = name

        self.qmin = -(2 ** (nbit - 1))
        self.qmax =  (2 ** (nbit - 1)) - 1

        self.module.register_forward_pre_hook(lambda m, xs: tuple(self.qfunc(x) for x in xs))

        print(f"[info] AUniformFloat nbit: {nbit}")
        print(f"[info] AUniformFloat scale: {scale}")

    def qfunc(self, x):
        return torch.clamp((x * self.scale).round(), self.qmin, self.qmax) / self.scale

class AUniformFloatObserver:
    def __init__(self, module, name, nbit):
        # args parsing
        self.xmin =  float("inf")
        self.xmax = -float("inf")

        self.module = module
        self.name = name

        self.qmax = 2 ** (nbit - 1)
        self.qstep = 0

        self.module.register_forward_pre_hook(lambda m, xs: tuple(self.qfunc(x) for x in xs))

        print(f"[info] AUniformFloatObserver nbit: {nbit}")

    def qfunc(self, x):
        self.xmin = min(self.xmin, x.min())
        self.xmax = max(self.xmax, x.max())
        self.scale = self.qmax / max(abs(self.xmin), abs(self.xmax))
        return x
