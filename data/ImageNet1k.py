import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import tqdm

class ImageNet1k(Dataset):
    def __init__(self, root, transform=None, preload=False):
        self.root = root
        self.transform = transform
        self.X = []
        self.Y = []
        self.samples = []
        self.preload = preload

        # Manually walk the directory to collect image paths and labels
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(sorted(os.listdir(root)))}
        for cls_name in tqdm.tqdm(class_to_idx):
            cls_dir = os.path.join(root, cls_name)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(".jpeg") or fname.lower().endswith(".jpg") or fname.lower().endswith(".png"):
                    if self.preload:
                        with Image.open(os.path.join(cls_dir, fname)) as img:
                            img = img.convert("RGB")
                        if self.transform:
                            img = self.transform(img)
                        
                        self.X.append(img)
                        self.Y.append(class_to_idx[cls_name])
                    else:
                        self.X.append(os.path.join(cls_dir, fname))
                        self.Y.append(class_to_idx[cls_name])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.preload:
            return self.X[idx], self.Y[idx]

        img_path, label = self.X[idx], self.Y[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, label

def imagenet1k_finetune(root):
    return ImageNet1k(root, transform=transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]), preload=True)

def imagenet1k_validset(root):
    return ImageNet1k(root, transform=transforms.Compose([
        transforms.Resize(232),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]), preload=False)

