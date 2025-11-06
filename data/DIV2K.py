import tqdm
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import os
import numpy as np
import torch
import skimage.color as sc
import imageio
import random

def load_image_as_Tensor(im_file_name, style="RGB", rgb_range=1.0):
    data = imageio.imread(im_file_name)

    if style == "RGB":
        if data.ndim == 2:
            data = np.stack((data,)*3, axis=-1)
    elif style == "Y":
        if data.ndim == 2:
            data = np.expand_dims(data, axis=2)
        
        if data.shape[2] == 3:
            data = np.expand_dims(sc.rgb2ycbcr(data)[:, :, 0], 2)
    else:
        assert False, "[erro] unknown style; should be Y or RGB"

    data = np.ascontiguousarray(np.transpose(data, (2,0,1)))
    data = torch.Tensor(data).float().mul_(rgb_range/255.)

    return data

def get_patch(im_lr, im_hr, lr_patch_size=21, scale=2):
    lw = im_lr.shape[2]
    lh = im_lr.shape[1]

    ix = random.randrange(0, lw - lr_patch_size + 1)
    iy = random.randrange(0, lh - lr_patch_size + 1)

    im_lr_patch = im_lr[:, iy      : iy+lr_patch_size,        ix      : ix+lr_patch_size       ]
    im_hr_patch = im_hr[:, iy*scale:(iy+lr_patch_size)*scale, ix*scale:(ix+lr_patch_size)*scale]

    return im_lr_patch, im_hr_patch

class DIV2K(Dataset):
    def __init__(self, root, scale, rgb_range, indices, repeat=1, lr_patch_size=0, preload=-1):
        super(DIV2K, self).__init__()
        self.root = root
        self.indices = indices
        
        self.repeat = repeat
        self.N = len(indices) * repeat

        self.preload_id = [False] * len(indices)
        self.lr_patch_size = lr_patch_size

        self.X, self.Y = [], []
        self.scale = scale
        self.rgb_range = rgb_range
        
        for ii, i in tqdm.tqdm(enumerate(indices)):
            if ii >= preload:
                break

            X_data, Y_data = self.load_image_pair(i)
            self.X.append(X_data)
            self.Y.append(Y_data)

            self.preload_id[ii] = True

    def load_image_pair(self, i):
        X_im_file_name = os.path.join(self.root, f"DIV2K_train_LR_bicubic/X{self.scale}/{i:04d}x{self.scale}.png")
        X_data = load_image_as_Tensor(X_im_file_name, "RGB", self.rgb_range)

        Y_im_file_name = os.path.join(self.root, f"DIV2K_train_HR/{i:04d}.png")
        Y_data = load_image_as_Tensor(Y_im_file_name, "RGB", self.rgb_range)

        return X_data, Y_data

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        ii = idx // self.repeat
        i = self.indices[ii]

        im_lr, im_hr = None, None
        if self.preload_id[ii]:
            im_lr = self.X[i]
            im_hr = self.Y[i]
        else:
            im_lr, im_hr = self.load_image_pair(i)

        if self.lr_patch_size > 0:
            im_lr_patch, im_hr_patch = get_patch(im_lr, im_hr, self.lr_patch_size, self.scale)

            if self.repeat > 1:
                if np.random.uniform(0,1) < 0.5:
                    im_lr_patch = transforms.functional.hflip(im_lr_patch)
                    im_hr_patch = transforms.functional.hflip(im_hr_patch)
                    
                if np.random.uniform(0,1) < 0.5:
                    im_lr_patch = transforms.functional.vflip(im_lr_patch)
                    im_hr_patch = transforms.functional.vflip(im_hr_patch)
                    
                if np.random.uniform(0,1) < 0.5:
                    im_lr_patch = transforms.functional.rotate(im_lr_patch, 90)
                    im_hr_patch = transforms.functional.rotate(im_hr_patch, 90)
            
            return im_lr_patch, im_hr_patch

        return im_lr, im_hr

def div2k_2x_rgb_trainset_8_21x21_all(root):
    return DIV2K(root, 2, 255.0, list(range(  1, 801)), repeat=8, lr_patch_size=21, preload=-1)

def div2k_2x_rgb_trainset_8_21x21_200(root):
    return DIV2K(root, 2, 255.0, list(range(  1, 201)), repeat=8, lr_patch_size=21, preload=-1)

def div2k_3x_rgb_trainset_8_21x21_all(root):
    return DIV2K(root, 3, 255.0, list(range(  1, 801)), repeat=8, lr_patch_size=21, preload=-1)

def div2k_3x_rgb_trainset_8_21x21_200(root):
    return DIV2K(root, 3, 255.0, list(range(  1, 201)), repeat=8, lr_patch_size=21, preload=-1)

def div2k_4x_rgb_trainset_8_21x21_all(root):
    return DIV2K(root, 4, 255.0, list(range(  1, 801)), repeat=8, lr_patch_size=21, preload=-1)

def div2k_4x_rgb_trainset_8_21x21_200(root):
    return DIV2K(root, 4, 255.0, list(range(  1, 201)), repeat=8, lr_patch_size=21, preload=-1)

def div2k_4x_rgbf_trainset_8_42x42_200(root):
    return DIV2K(root, 4,   1.0, list(range(  1, 201)), repeat=8, lr_patch_size=42, preload=-1)

def div2k_2x_rgb_validset(root):
    return DIV2K(root, 2, 255.0, list(range(801, 811)), repeat=1, lr_patch_size=0, preload=-1)

def div2k_2x_rgb_testset(root):
    return DIV2K(root, 2, 255.0, list(range(801, 901)), repeat=1, lr_patch_size=0, preload=-1)

def div2k_3x_rgb_validset(root):
    return DIV2K(root, 3, 255.0, list(range(801, 811)), repeat=1, lr_patch_size=0, preload=-1)

def div2k_3x_rgb_testset(root):
    return DIV2K(root, 3, 255.0, list(range(801, 901)), repeat=1, lr_patch_size=0, preload=-1)

def div2k_4x_rgb_validset(root):
    return DIV2K(root, 4, 255.0, list(range(801, 811)), repeat=1, lr_patch_size=0, preload=-1)

def div2k_4x_rgb_testset(root):
    return DIV2K(root, 4, 255.0, list(range(801, 901)), repeat=1, lr_patch_size=0, preload=-1)