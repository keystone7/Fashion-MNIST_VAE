from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

def make_dataloader():
    dataset = FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)
    return loader

if __name__ == "__main__":
    loader = make_dataloader()
    dataset = loader.dataset
    image, label = dataset[0]
    print(len(dataset), image.shape, dataset.classes[label])
    images, labels = next(iter(loader))
    print(len(loader), images.shape, labels.shape)