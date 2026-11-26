from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

def make_dataloader(train=True, batch_size=64):
    dataset = FashionMNIST(root="data", train=train, download=True, transform=ToTensor())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train, drop_last=train)
    return loader

if __name__ == "__main__":
    loader = make_dataloader()
    dataset = loader.dataset
    image, label = dataset[0]
    print(len(dataset), image.shape, dataset.classes[label])
    images, labels = next(iter(loader))
    print(len(loader), images.shape, labels.shape)