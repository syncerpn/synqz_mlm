from torch.utils.data import Dataset
import numpy as np
import torch
import skimage.color as sc
import imageio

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

class SingleImage(Dataset):
    def __init__(self, root, style, rgb_range):
        super(SingleImage, self).__init__()
        self.x = load_image_as_Tensor(root, style, rgb_range)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self.x

def single_image_rgb(root):
    return SingleImage(root, "RGB", 255.0)

def single_image_rgbf(root):
    return SingleImage(root, "RGB",   1.0)

def single_image_y(root):
    return SingleImage(root,   "Y", 255.0)

def single_image_yf(root):
    return SingleImage(root,   "Y",   1.0)
