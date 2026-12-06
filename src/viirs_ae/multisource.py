
"""Multi-source representation models and target adapter."""

import numpy as np
import torch
from torch import nn


def adapt_dataset_tensors(tensors):

    x, hidden_target, h, o, c = tensors

    if hidden_target.ndim != 2:
        raise ValueError("Expected matrix targets")

    n, d = hidden_target.shape

    if x.shape != (n, 2*d):
        raise ValueError("Invalid input dimensions")

    for mask in (h, o, c):
        if mask.shape != (n, d):
            raise ValueError("Invalid mask dimensions")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Nonbinary mask")

    h, o, c = h.bool(), o.bool(), c.bool()

    if torch.any(h & ~o):
        raise ValueError("Hidden natural missing value")

    if not torch.equal(c, o & ~h):
        raise ValueError("Corrupted mask mismatch")

    signal = x[:, :d]

    if not torch.equal(x[:, d:], c.to(x.dtype)):
        raise ValueError("Input mask mismatch")

    if torch.any(signal[~c] != 0):
        raise ValueError("Unavailable input is not zero")

    if torch.any(hidden_target[~h] != 0):
        raise ValueError("Unexpected hidden target")

    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite input")

    if not torch.isfinite(hidden_target).all():
        raise ValueError("Nonfinite target")

    if not c.any(dim=1).all():
        raise ValueError("Empty input row")

    full_target = torch.where(
        c, signal, hidden_target
    )

    if torch.any(full_target[~o] != 0):
        raise ValueError("Natural missing target mismatch")

    return {
        "signal": signal,
        "full_target": full_target,
        "original_mask": o,
        "hidden_mask": h,
        "corrupted_mask": c
    }


class MultiSourceAE(nn.Module):

    def __init__(
        self,
        dimensions,
        latent_dimensions,
        ablation,
        nonlinear=True,
        hidden_dimensions=32
    ):
        super().__init__()

        if ablation not in ("A0", "A1", "A2", "A3"):
            raise ValueError("Unknown ablation")

        if latent_dimensions not in (2, 4, 8):
            raise ValueError("Invalid latent dimensions")

        if dimensions < latent_dimensions:
            raise ValueError("Invalid input dimensions")

        self.dimensions = dimensions
        self.latent_dimensions = latent_dimensions
        self.ablation = ablation
        self.mask_input = ablation in ("A2", "A3")

        input_dimensions = (
            2*dimensions if self.mask_input
            else dimensions
        )

        activation = nn.GELU if nonlinear else nn.Identity

        self.encoder = nn.Sequential(
            nn.Linear(input_dimensions, hidden_dimensions),
            activation(),
            nn.Linear(hidden_dimensions, latent_dimensions)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dimensions, hidden_dimensions),
            activation(),
            nn.Linear(hidden_dimensions, dimensions)
        )

    def forward(self, signal, corrupted_mask):

        if signal.ndim != 2:
            raise ValueError("Expected signal matrix")

        if signal.shape != corrupted_mask.shape:
            raise ValueError("Mask shape mismatch")

        if signal.shape[1] != self.dimensions:
            raise ValueError("Feature dimension mismatch")

        if not torch.all(
            (corrupted_mask == 0)
            | (corrupted_mask == 1)
        ):
            raise ValueError("Nonbinary mask")

        mask = corrupted_mask.bool()

        safe = torch.where(
            mask, signal, torch.zeros_like(signal)
        )

        if not torch.isfinite(safe).all():
            raise ValueError("Nonfinite available signal")

        if self.mask_input:
            model_input = torch.cat(
                [safe, mask.to(signal.dtype)], dim=1
            )
        else:
            model_input = safe

        latent = self.encoder(model_input)
        prediction = self.decoder(latent)

        return prediction, latent


class OriginalFeatureSpace:

    def transform(self, signal):
        x = np.asarray(signal, dtype=np.float64)

        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Invalid feature matrix")

        return x.copy()


class MeanImputedPCA:

    def __init__(self, latent_dimensions):
        if latent_dimensions not in (2, 4, 8):
            raise ValueError("Invalid latent dimensions")
        self.latent_dimensions = latent_dimensions
        self.fitted = False

    def fit(self, signal, observed_mask):

        x = np.asarray(signal, dtype=np.float64)
        mask = np.asarray(observed_mask)

        if x.ndim != 2 or mask.shape != x.shape:
            raise ValueError("Shape mismatch")

        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Nonbinary mask")

        mask = mask.astype(bool)

        if not np.isfinite(x[mask]).all():
            raise ValueError("Nonfinite observed signal")

        counts = mask.sum(axis=0)

        if (counts == 0).any():
            raise ValueError("Unobserved training feature")

        if min(x.shape) < self.latent_dimensions:
            raise ValueError("Insufficient PCA dimensions")

        self.mean = (
            np.where(mask, x, 0).sum(axis=0)
            / counts
        )

        filled = np.where(mask, x, self.mean)

        _, _, vt = np.linalg.svd(
            filled - self.mean,
            full_matrices=False
        )

        self.components = vt[:self.latent_dimensions]
        self.fitted = True
        return self

    def transform(self, signal, observed_mask):

        if not self.fitted:
            raise RuntimeError("PCA not fitted")

        x = np.asarray(signal, dtype=np.float64)
        mask = np.asarray(observed_mask)

        if x.ndim != 2 or x.shape != mask.shape:
            raise ValueError("Shape mismatch")

        if x.shape[1] != len(self.mean):
            raise ValueError("Feature mismatch")

        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Nonbinary mask")

        mask = mask.astype(bool)

        if not np.isfinite(x[mask]).all():
            raise ValueError("Nonfinite observed signal")

        filled = np.where(mask, x, self.mean)

        return (
            filled - self.mean
        ) @ self.components.T

    def inverse_transform(self, latent):
        if not self.fitted:
            raise RuntimeError("PCA not fitted")
        return latent @ self.components + self.mean


class RandomProjection:

    def __init__(
        self, dimensions, latent_dimensions, seed
    ):
        if latent_dimensions not in (2, 4, 8):
            raise ValueError("Invalid latent dimensions")

        if dimensions < latent_dimensions:
            raise ValueError("Invalid input dimensions")

        rng = np.random.default_rng(seed)

        matrix = rng.normal(
            size=(dimensions, latent_dimensions)
        )

        self.projection, _ = np.linalg.qr(
            matrix, mode="reduced"
        )

    def transform(self, signal):
        x = np.asarray(signal, dtype=np.float64)

        if x.ndim != 2:
            raise ValueError("Expected feature matrix")

        if x.shape[1] != self.projection.shape[0]:
            raise ValueError("Feature mismatch")

        if not np.isfinite(x).all():
            raise ValueError("Nonfinite signal")

        return x @ self.projection

    def inverse_transform(self, latent):
        return latent @ self.projection.T
