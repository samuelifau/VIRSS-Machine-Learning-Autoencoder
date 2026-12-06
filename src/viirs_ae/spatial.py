"""Historical date-level spatial encoder, separate from temporal models."""
from torch import nn
import torch


class SpatialAutoencoder(nn.Module):
    def __init__(self, n_pixels, hidden_dim, latent_dim):
        super().__init__()
        # Values and observation mask are separate input channels.
        self.encoder = nn.Sequential(
            nn.Linear(n_pixels * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_pixels),
        )

    def forward(self, values, mask):
        inputs = torch.cat([values, mask], dim=1)
        z = self.encoder(inputs)
        reconstruction = self.decoder(z)
        return reconstruction, z


def masked_mse(pred, target, mask):
    weights = mask.float()
    denom = weights.sum()
    if denom.item() == 0:
        return None
    return (((pred - target) ** 2) * weights).sum() / denom
