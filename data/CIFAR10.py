import torchvision.transforms as transforms
import torchvision.datasets as datasets

def cifar10_trainset(root):
	return datasets.CIFAR10(root=root, download=True, train=True, transform=transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, 4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]))

def cifar10_testset(root):
	return datasets.CIFAR10(root=root, download=True, train=False, transform=transforms.Compose([
        transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]))