import torch
from model import VAE
from torchvision.utils import save_image

if __name__ == "__main__":
    model = VAE()
    weights = torch.load("outputs/vae.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    with torch.inference_mode():
        z = torch.randn(16, 16)
        generated = model.decoder(z)

    save_image(generated, "outputs/generated.png", nrow=4)