import torch
from dataset import make_dataloader
from model import VAE
from torchvision.utils import save_image

if __name__ == "__main__":
    loader = make_dataloader(train=False, batch_size=8)
    images, _ = next(iter(loader))

    model = VAE()
    weights = torch.load("outputs/vae.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    with torch.inference_mode():
        reconstructed, _, _ = model(images)
        comparison = torch.cat([images, reconstructed], dim=0)

    save_image(comparison, "outputs/reconstructed.png", nrow=8)