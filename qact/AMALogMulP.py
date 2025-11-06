import torch
import torch.nn.functional as F
import math
import types

def _pass(x):
    pass

def _malogmul(x, w):
    # Avoid recomputing abs multiple times
    ax = torch.abs(x)
    aw = torch.abs(w)

    # log2(abs)
    xlogmr = torch.log2(ax)
    wlogmr = torch.log2(aw)

    # floor parts
    xlogm = torch.floor(xlogmr)
    wlogm = torch.floor(wlogmr)

    # keep only fractional parts
    xlogmr = xlogmr - xlogm
    wlogmr = wlogmr - wlogm

    # mantissa approx
    xlogmr = torch.pow(2.0, wlogmr) + torch.pow(2.0, xlogmr) - 1.0
    wlogm = wlogm + xlogm

    # conditional correction
    mask = xlogmr > 2
    if mask.any():
        xlogmr = torch.where(mask, (xlogmr - 1.0) * 2.0, xlogmr)

    # apply exponent
    xlogmr = xlogmr * torch.pow(2.0, wlogm)

    # zero handling
    mask_zero = (aw == 0) | (ax == 0)
    if mask_zero.any():
        xlogmr = xlogmr.masked_fill(mask_zero, 0.0)

    # sign correction
    sign_mask = torch.logical_xor(w >= 0, x >= 0)
    if sign_mask.any():
        xlogmr = torch.where(sign_mask, -xlogmr, xlogmr)

    torch.cuda.empty_cache()
    return xlogmr

def linear_hook(module, inputs, output):
    x = inputs[0]
    print(x.shape)
    w = module.weight
    b = module.bias

    x_exp = x.unsqueeze(1)
    w_exp = w.unsqueeze(0)

    prod = _malogmul(x_exp, w_exp)

    y = prod.sum(-1)

    if b is not None:
        y = y + b

    return y

def conv_hook(module, inputs, output):
    x = inputs[0]   # [N, Cin, H, W]
    print(x.shape)
    w = module.weight
    b = module.bias
    N, Cin, H, W = x.shape
    Cout, _, Kh, Kw = w.shape

    x_unf = F.unfold(x, kernel_size=(Kh, Kw), stride=module.stride, padding=module.padding, dilation=module.dilation)  # [N, Cin*Kh*Kw, L]
    w_flat = w.view(Cout, -1)

    # log-mul elementwise then sum
    outs = []
    for i in range(Cout):
        wi = w_flat[i].unsqueeze(0).unsqueeze(-1)   # [1, Cin*Kh*Kw, 1]
        prod = _malogmul(x_unf, wi)
        out_i = prod.sum(1, keepdim=True)           # [N,1,L]
        outs.append(out_i)
        torch.cuda.empty_cache()
    out = torch.cat(outs, dim=1)                    # [N,Cout,L]

    # reshape back to feature map
    Hout = (H + 2*module.padding[0] - module.dilation[0]*(Kh-1) - 1)//module.stride[0] + 1
    Wout = (W + 2*module.padding[1] - module.dilation[1]*(Kw-1) - 1)//module.stride[1] + 1
    out = out.view(N, Cout, Hout, Wout)

    if b is not None:
        out = out + b.view(1, -1, 1, 1)
    torch.cuda.empty_cache()
    return out

class AMALogMulP:
    def __init__(self, module, name, args):
        # args parsing
        nbit, qstep = args
        nbit = int(nbit)
        qstep = int(qstep)

        self.module = module
        self.name = name

        self.scale = 2 ** qstep
        self.qmin = 0
        self.qmax = (2 ** nbit) - 1

        self.module.register_forward_pre_hook(lambda m, xs: tuple(self.qfunc(x) for x in xs))
        self.module.forward = _pass

        if isinstance(self.module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            self.module.register_forward_hook(conv_hook)
        elif isinstance(module, torch.nn.Linear):
            self.module.register_forward_hook(linear_hook)
        else:
            assert False, "[erro] unimplemented"
        
        print(f"[info] AMALogMulP nbit: {nbit}")
        print(f"[info] AMALogMulP qstep: {qstep}")

    def qfunc(self, x):
        return torch.clamp((x * self.scale).round(), self.qmin, self.qmax) / self.scale

class AMALogMulPObserver:
    def __init__(self, module, name, nbit):
        # args parsing
        self.xmin =  float("inf")
        self.xmax = -float("inf")

        self.module = module
        self.name = name

        self.qmax = (2 ** nbit) - 1
        self.qstep = 0

        self.module.register_forward_pre_hook(lambda m, xs: tuple(self.qfunc(x) for x in xs))

        print(f"[info] AMALogMulPObserver nbit: {nbit}")

    def qfunc(self, x):
        self.xmin = min(self.xmin, x.min())
        self.xmax = max(self.xmax, x.max())
        self.qstep = math.ceil(math.log2(self.qmax / max(abs(self.xmin), abs(self.xmax))))
        return x
