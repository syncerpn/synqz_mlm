import torch
import torch.nn.functional as F

def load_qstep_config(config_file):
    raw_data = []
    with open(config_file, "r") as f:
        raw_data = f.readlines()

    data = [d.strip().split() for d in raw_data]

    return {str(k): int(v) for k, v in data}

def set_round(w, s, t):
    qf = w * s
    d = torch.stack([torch.abs(qf - ti) for ti in t])
    ii = torch.argmin(d, dim=0)
    q = torch.tensor(t).cuda()[ii]
    return q / s

class MALog:
    def __init__(self, param, name, args):
        nbit, threshold, qstep = args
        nbit = int(nbit)
        threshold = int(threshold)
        qstep = int(qstep)

        self.param = param
        self.name = name
        self.param_o = param.clone()

        self.scale = 2 ** qstep
        self.threshold = threshold

        self.custom_quantized_weight_set = [0] + [2 ** i for i in range(nbit)]

        self.value_set = [a for a in range(1-(2**(nbit-1)), 2**(nbit-1)) if any((abs(a) + t) & (abs(a) + t - 1) == 0 for t in range(-threshold, threshold+1))]

        print(f"[info] MALog qstep: {qstep}")
        print(f"[info] MALog {nbit} bits - threshold {threshold}")
        print(f"[info] MALog value set: {self.value_set}")

    def load(self, checkpoint):
        pass

    def save(self, checkpoint):
        pass

    def parameters(self):
        return []

    def distance(self):
        w_diff = torch.stack([torch.abs(torch.abs(self.param) - k / self.scale) - self.threshold / self.scale for k in self.custom_quantized_weight_set])
        w_diff_min, _ = torch.min(w_diff, dim=0)
        w_diff_min_soft = F.relu(w_diff_min)
        return torch.sum(w_diff_min_soft)

    def quantize(self):
        param_q = set_round(self.param, self.scale, self.value_set)
        self.param_o.copy_(self.param)
        self.param.copy_(param_q)

    def revert(self):
        self.param.copy_(self.param_o)