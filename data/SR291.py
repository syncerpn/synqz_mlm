import numpy as np
import torch
import os
import skimage.color as sc
import skimage.transform as st
import imageio
import torchvision.transforms as transforms
import tqdm
from torch.utils.data import Dataset
import random

def get_patch(im_lr, im_hr, lr_patch_size=21, scale=2):
    lw = im_lr.shape[2]
    lh = im_lr.shape[1]

    ix = random.randrange(0, lw - lr_patch_size + 1)
    iy = random.randrange(0, lh - lr_patch_size + 1)

    im_lr_patch = im_lr[:, iy      : iy+lr_patch_size,        ix      : ix+lr_patch_size       ]
    im_hr_patch = im_hr[:, iy*scale:(iy+lr_patch_size)*scale, ix*scale:(ix+lr_patch_size)*scale]

    return im_lr_patch, im_hr_patch
    
class SR291(Dataset):
    def __init__(self, root, scale, style, rgb_range, repeat=1, lr_patch_size=0):
        super(SR291, self).__init__()
        self.root = root

        file_list = os.listdir(root)
        self.repeat = repeat
        self.N = len(file_list)

        self.lr_patch_size = lr_patch_size

        self.X, self.Y = [], []
        self.scale = scale
        self.rgb_range = rgb_range

        for file_name in tqdm.tqdm(file_list, total=len(file_list)):
            Y_im_file_name = os.path.join(root, file_name)
            Y_data = imageio.imread(Y_im_file_name)

            ih, iw, ic = Y_data.shape
            nih = ih - ih % scale
            niw = iw - iw % scale

            Y_data = Y_data[:nih, :niw, :]
            X_data = st.resize(Y_data, (nih//scale, niw//scale))

            if style == "RGB":
                if X_data.ndim == 2:
                    X_data = np.stack((X_data,)*3, axis=-1)
            elif style == "Y":
                if X_data.ndim == 2:
                    X_data = np.expand_dims(X_data, axis=2)
                
                if X_data.shape[2] == 3:
                    X_data = np.expand_dims(sc.rgb2ycbcr(X_data)[:, :, 0], 2)
            else:
                assert False, "[erro] unknown style; should be Y or RGB"

            X_data = np.ascontiguousarray(np.transpose(X_data, (2,0,1)))
            X_data = torch.Tensor(X_data).float().mul_(rgb_range/255.)
            self.X.append(X_data)

            if style == "RGB":
                if Y_data.ndim == 2:
                    Y_data = np.stack((Y_data,)*3, axis=-1)
            elif style == "Y":
                if Y_data.ndim == 2:
                    Y_data = np.expand_dims(Y_data, axis=2)
                
                if Y_data.shape[2] == 3:
                    Y_data = np.expand_dims(sc.rgb2ycbcr(Y_data)[:, :, 0], 2)
            else:
                assert False, "[erro] unknown style; should be Y or RGB"

            Y_data = np.ascontiguousarray(np.transpose(Y_data, (2,0,1)))
            Y_data = torch.Tensor(Y_data).float().mul_(rgb_range/255.)
            self.Y.append(Y_data)

    def __len__(self):
        return self.N * self.repeat

    def __getitem__(self, idx):
        im_idx = idx % self.N
        im_hr = self.Y[im_idx]
        im_lr = self.X[im_idx]

        im_lr_patch, im_hr_patch = get_patch(im_lr, im_hr, self.lr_patch_size, self.scale)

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

def sr291_2x_rgb_trainset_1024_21x21(root):
    return SR291(root, 2, "RGB", 1.0, repeat=1024, lr_patch_size=21)

def sr291_2x_y_trainset_1024_21x21(root):
    return SR291(root, 2,   "Y", 1.0, repeat=1024, lr_patch_size=21)