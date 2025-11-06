import torch

from model.IDAG import idag_m1, idag_m2, idag_m3
from model.SVDSR import svdsr_8_64
from model.SMSR import smsr_64
from model.EDSR import edsr, edsr_baseline, edsr_x3, edsr_x4, edsr_baseline_x4

from model.ResNet20 import resnet20
from model.ResNet50 import resnet50
from model.ResNet18 import resnet18
from model.PVT import pvt_small, pvt_tiny
from model.PVTv2 import pvt_v2_b0
from model.HiTSIR import hit_sir_x2, hit_sir_x3, hit_sir_x4
from model.HiTSNG import hit_sng_x2, hit_sng_x3, hit_sng_x4
from model.HiTSRF import hit_srf_x2, hit_srf_x3, hit_srf_x4

_models = {
    "idag_m1": idag_m1,
    "idag_m2": idag_m2,
    "idag_m3": idag_m3,
    "svdsr_8_64": svdsr_8_64,
    "smsr_64": smsr_64,
    "edsr": edsr,
    "edsr_x3": edsr_x3,
    "edsr_x4": edsr_x4,
    "edsr_baseline": edsr_baseline,
    "edsr_baseline_x4": edsr_baseline_x4,
    "resnet20": resnet20,
    "resnet50": resnet50,
    "resnet18": resnet18,
    "pvt_small": pvt_small,
    "pvt_tiny": pvt_tiny,
    "pvt_v2_b0": pvt_v2_b0,
    "hit_sir_x2": hit_sir_x2,
    "hit_sir_x3": hit_sir_x3,
    "hit_sir_x4": hit_sir_x4,
    "hit_sng_x2": hit_sng_x2,
    "hit_sng_x3": hit_sng_x3,
    "hit_sng_x4": hit_sng_x4,
    "hit_srf_x2": hit_srf_x2,
    "hit_srf_x3": hit_srf_x3,
    "hit_srf_x4": hit_srf_x4,
}

def config(args):
    assert args.core in _models, f"[erro] unknown tag for model: {args.core}"
    core = _models[args.core]()

    if args.checkpoint:
        print(f"[info] load core from torch checkpoint: {args.checkpoint}")
        if callable(getattr(core, "load", None)):
            core.load(args.checkpoint)
        else:
            checkpoint_data = torch.load(args.checkpoint, map_location="cuda:0")
            core.load_state_dict(checkpoint_data, strict=False)

    return core

print("[ ok ] Module 'model'")