import numpy as np
import torch
import tqdm
from torch.utils.data import Dataset

class SetNB(Dataset):
    def __init__(self, root, N, scale):
        super(SetNB, self).__init__()
        self.X, self.Y = [], []
        self.scale = scale
        for i in tqdm.tqdm(range(N)):
            im_file_name = root + "im_" + str(i)
            data = np.fromfile(im_file_name, dtype=np.float32)
            imw = data[0].astype(np.int32)
            imh = data[1].astype(np.int32)
            im_data = np.reshape(data[2:], [1, imh, imw])
            self.X.append(torch.Tensor(im_data))

            gt_file_name = root + "gt_" + str(i)
            data = np.fromfile(gt_file_name, dtype=np.float32)
            gtw = data[0].astype(np.int32)
            gth = data[1].astype(np.int32)
            gt_data = np.reshape(data[2:], [1, gth, gtw])
            self.Y.append(torch.Tensor(gt_data))
            self.N = N

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

def set14b_2x_testset(root):
    return SetNB(root, 14, 2)

def set5b_2x_testset(root):
    return SetNB(root,  5, 2)