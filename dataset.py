from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

dataset = FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
image, label = dataset[0]
print(len(dataset), image.shape, dataset.classes[label])

loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)
images, labels = next(iter(loader))

print(len(loader), images.shape, labels.shape)