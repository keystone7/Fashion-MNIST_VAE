from torch.nn import functional as F
from model import VAE
from dataset import make_dataloader
import torch
from pathlib import Path

def vae_loss(output, images, mu, logvar):
    reconstruction = F.binary_cross_entropy(output, images, reduction="sum")
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum()
    avg = (reconstruction + kl) / images.shape[0]
    return avg

if __name__ == "__main__":
    model = VAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = make_dataloader()

    for epoch in range(1, 6):
        total_loss = 0.0
        image_count = 0

        for images, _ in loader:
            optimizer.zero_grad()
            output, mu, logvar = model(images)
            loss = vae_loss(output, images, mu, logvar)
            loss.backward()
            optimizer.step()

            batch_size = images.shape[0]
            total_loss += loss.item() * batch_size
            image_count += batch_size

        print(f"Epoch {epoch} | Images: {image_count} | Loss: {total_loss / image_count:.4f}")

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), output_dir / "vae.pt")