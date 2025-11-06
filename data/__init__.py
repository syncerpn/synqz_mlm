#this is how to deal with "Too many open files" error. Shitty
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")

from data.SR291 import sr291_2x_rgb_trainset_1024_21x21, sr291_2x_y_trainset_1024_21x21
from data.SR291B import sr291b_2x_trainset_21x21_all, sr291b_2x_trainset_21x21_128000
from data.SetN import set14_2x_rgb_testset, set5_2x_rgb_testset, set14_3x_rgb_testset, set5_3x_rgb_testset, set14_4x_rgb_testset, set5_4x_rgb_testset, \
                      set14_2x_rgbf_testset, set5_2x_rgbf_testset, set14_3x_rgbf_testset, set5_3x_rgbf_testset, set14_4x_rgbf_testset, set5_4x_rgbf_testset

from data.SetNB import set14b_2x_testset, set5b_2x_testset
from data.DIV2K import div2k_2x_rgb_trainset_8_21x21_all, div2k_2x_rgb_trainset_8_21x21_200, div2k_2x_rgb_validset, div2k_2x_rgb_testset, \
                       div2k_3x_rgb_trainset_8_21x21_all, div2k_3x_rgb_trainset_8_21x21_200, div2k_3x_rgb_validset, div2k_3x_rgb_testset, \
                       div2k_4x_rgb_trainset_8_21x21_all, div2k_4x_rgb_trainset_8_21x21_200, div2k_4x_rgb_validset, div2k_4x_rgb_testset, \
                       div2k_4x_rgbf_trainset_8_42x42_200

from data.B100 import b100_2x_rgb_testset, b100_3x_rgb_testset, b100_4x_rgb_testset
from data.Urban100 import urban100_2x_rgb_testset, urban100_3x_rgb_testset, urban100_4x_rgb_testset
from data.CIFAR10 import cifar10_trainset, cifar10_testset
from data.ImageNet1k import imagenet1k_finetune, imagenet1k_validset
from data.SingleImage import single_image_rgb, single_image_rgbf, single_image_y, single_image_yf

_trainsets = {
    "cifar10": cifar10_trainset,
    "imagenet1k_finetune": imagenet1k_finetune,
    "div2k_2x": div2k_2x_rgb_trainset_8_21x21_all,
    "div2k_2x_200": div2k_2x_rgb_trainset_8_21x21_200,
    "div2k_4x": div2k_4x_rgb_trainset_8_21x21_all,
    "div2k_4x_200": div2k_4x_rgb_trainset_8_21x21_200,
    "div2k_4x_rgbf_trainset_8_42x42_200": div2k_4x_rgbf_trainset_8_42x42_200,
    "div2k_3x": div2k_3x_rgb_trainset_8_21x21_all,
    "div2k_3x_200": div2k_3x_rgb_trainset_8_21x21_200,
    "sr291_2x_rgb": sr291_2x_rgb_trainset_1024_21x21,
    "sr291_2x_y": sr291_2x_y_trainset_1024_21x21,
    "sr291b_2x": sr291b_2x_trainset_21x21_all,
    "sr291b_2x_128000": sr291b_2x_trainset_21x21_128000,
}

_testsets = {
    "cifar10": cifar10_testset,
    "imagenet1k_testset": imagenet1k_validset,
    "div2k_2x_valid": div2k_2x_rgb_validset,
    "div2k_2x": div2k_2x_rgb_testset,
    "div2k_3x_valid": div2k_3x_rgb_validset,
    "div2k_3x": div2k_3x_rgb_testset,
    "div2k_4x_valid": div2k_4x_rgb_validset,
    "div2k_4x": div2k_4x_rgb_testset,
    
    "set14_2x_rgb": set14_2x_rgb_testset,
    "set5_2x_rgb": set5_2x_rgb_testset,
    "set14_3x_rgb": set14_3x_rgb_testset,
    "set5_3x_rgb": set5_3x_rgb_testset,
    "set14_4x_rgb": set14_4x_rgb_testset,
    "set5_4x_rgb": set5_4x_rgb_testset,

    "set14_2x_rgbf": set14_2x_rgbf_testset,
    "set5_2x_rgbf": set5_2x_rgbf_testset,
    "set14_3x_rgbf": set14_3x_rgbf_testset,
    "set5_3x_rgbf": set5_3x_rgbf_testset,
    "set14_4x_rgbf": set14_4x_rgbf_testset,
    "set5_4x_rgbf": set5_4x_rgbf_testset,
    
    "set14b_2x": set14b_2x_testset,
    "set5b_2x": set5b_2x_testset,
    "b100_2x_rgb": b100_2x_rgb_testset,
    "b100_3x_rgb": b100_3x_rgb_testset,
    "b100_4x_rgb": b100_4x_rgb_testset,
    "urban100_2x_rgb": urban100_2x_rgb_testset,
    "urban100_3x_rgb": urban100_3x_rgb_testset,
    "urban100_4x_rgb": urban100_4x_rgb_testset,
    
    "single_image_rgb": single_image_rgb,
    "single_image_rgbf": single_image_rgbf,
    "single_image_y": single_image_y,
    "single_image_yf": single_image_yf,
}

def load_trainset(args):
    assert args.trainset_tag in _trainsets, f"[erro] unknown tag for trainset: {args.trainset_tag}"
    return _trainsets[args.trainset_tag](args.trainset_dir)

def load_testset(args):
    assert args.testset_tag in _testsets, f"[erro] unknown tag for testset: {args.testset_tag}"
    return _testsets[args.testset_tag](args.testset_dir)

print("[ ok ] Module 'data'")