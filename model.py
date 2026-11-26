from torch import nn
import torch

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_layer = nn.Linear(784, 256)
        self.activation = nn.ReLU()
        self.mu_layer = nn.Linear(256, 16)
        self.logvar_layer = nn.Linear(256, 16)

    def forward(self, images):
        flat_images = images.flatten(start_dim=1)
        hidden = self.encoder_layer(flat_images)
        hidden = self.activation(hidden)

        mu = self.mu_layer(hidden)
        logvar = self.logvar_layer(hidden)
        return mu, logvar

def reparameterize(mu, logvar):
    eps = torch.randn_like(mu)
    std = torch.exp(logvar * 0.5)
    z = mu + std * eps
    return z

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = nn.ReLU()
        self.hidden_layer = nn.Linear(16, 256)
        self.output_layer = nn.Linear(256, 784)

    def forward(self, z):
        hidden = self.hidden_layer(z)
        hidden = self.activation(hidden)
        output = self.output_layer(hidden)
        output = torch.sigmoid(output)
        output = output.reshape(z.shape[0], 1, 28, 28)
        return output

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, images):
        mu, logvar = self.encoder(images)
        z = reparameterize(mu, logvar)
        output = self.decoder(z)
        return output, mu, logvar