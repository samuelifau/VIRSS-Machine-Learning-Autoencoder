#!/usr/bin/env python3
"""
Leakage-aware temporal representation autoencoder for THESIS_DD2.

Design:
- Fixed-length windows over eligible dates, independently within each split.
- Training windows use 2020-2022 only.
- Validation windows use 2023 only and select the checkpoint.
- Test windows use 2024 only and are evaluated after checkpoint selection.
- Input channels: standardized radiance, observation mask, calendar-gap feature.
- Reconstruction target: standardized radiance only, with masked loss.
- A shared encoder maps windows from all splits into the same latent space.
- Per-pixel representations are aggregated from that shared latent space.

This is representation learning, NOT forecasting.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SEED = 2026
WINDOW_LENGTH = 32
WINDOW_STRIDE = 8
LATENT_DIM = 16
HIDDEN_DIM = 64
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 300
PATIENCE = 30
NUM_WORKERS = 0

ROOT = Path.cwd()
DATA_DIR = (
    ROOT / "01_Data" / "02_Processed_Matrices"
    / "scenario_B_temporal_autoencoder"
)

REQUIRED_FILES = {
    "train_x": DATA_DIR / "train_standardized.csv",
    "train_m": DATA_DIR / "train_mask.csv",
    "val_x": DATA_DIR / "validation_standardized.csv",
    "val_m": DATA_DIR / "validation_mask.csv",
    "test_x": DATA_DIR / "test_standardized.csv",
    "test_m": DATA_DIR / "test_mask.csv",
    "split": DATA_DIR / "temporal_split_manifest.csv",
}

RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = (
    ROOT / "03_Results" / "05_Temporal_Representation_AE_V3"
    / f"run_{RUN_STAMP}"
)


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------

def load_pair(x_path: Path, m_path: Path, split_name: str):
    x_df = pd.read_csv(x_path)
    m_df = pd.read_csv(m_path)

    if "pixel_id" not in x_df.columns or "pixel_id" not in m_df.columns:
        raise ValueError(f"{split_name}: pixel_id column is required.")

    if x_df["pixel_id"].astype(str).tolist() != m_df["pixel_id"].astype(str).tolist():
        raise ValueError(f"{split_name}: pixel IDs/order do not match.")

    if list(x_df.columns) != list(m_df.columns):
        raise ValueError(f"{split_name}: radiance and mask date columns differ.")

    dates = pd.to_datetime(x_df.columns[1:], errors="raise")
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"{split_name}: dates duplicated or not chronological.")

    allowed_years = {"train": (2020, 2021, 2022), "validation": (2023,), "test": (2024,)}
    if not len(dates) or not dates.year.isin(allowed_years[split_name]).all():
        raise ValueError(f"{split_name}: dates outside the frozen split.")
    if x_df.pixel_id.isna().any() or x_df.pixel_id.duplicated().any():
        raise ValueError(f"{split_name}: missing or duplicate pixel IDs.")

    X = x_df.iloc[:, 1:].to_numpy(dtype=np.float32)
    M = m_df.iloc[:, 1:].to_numpy(dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError(
            f"{split_name}: standardized matrix must be finite; "
            "missing cells should be zero-filled."
        )

    if not np.isin(M, [0, 1]).all():
        raise ValueError(f"{split_name}: mask must contain only 0/1.")

    if np.any(np.abs(X[M == 0]) > 1e-6):
        raise ValueError(
            f"{split_name}: cells with mask=0 must be zero-filled."
        )

    return (
        x_df["pixel_id"].astype(str).to_numpy(),
        dates,
        X,
        M,
    )


def make_gap_feature(dates: pd.DatetimeIndex) -> np.ndarray:
    """Calendar gaps between consecutive eligible dates within this split."""
    gaps = np.zeros(len(dates), dtype=np.float32)
    if len(dates) > 1:
        delta_days = np.diff(dates.values).astype("timedelta64[D]").astype(np.float32)
        gaps[1:] = delta_days
    return np.clip(
        np.log1p(gaps) / np.log1p(60.0), 0.0, 1.0
    ).astype(np.float32)


def build_windows(
    X: np.ndarray,
    M: np.ndarray,
    dates: pd.DatetimeIndex,
    pixel_ids: np.ndarray,
    window_length: int,
    stride: int,
):
    """
    Return pixel-window samples.
    Input shape: (samples, window_length, 3)
    Target/mask shape: (samples, window_length)
    """
    n_pixels, n_dates = X.shape
    if n_dates < window_length:
        raise ValueError(
            f"Split has {n_dates} dates, shorter than window length {window_length}."
        )

    gap = make_gap_feature(dates)
    starts = list(range(0, n_dates - window_length + 1, stride))
    # Ensure the final possible window is included.
    final_start = n_dates - window_length
    if starts[-1] != final_start:
        starts.append(final_start)

    xs, ys, ms = [], [], []
    metadata = []

    for pixel_idx in range(n_pixels):
        for window_idx, start in enumerate(starts):
            end = start + window_length
            xw = X[pixel_idx, start:end]
            mw = M[pixel_idx, start:end]

            # Exclude a pixel-window with no observed target values.
            if mw.sum() == 0:
                continue

            gw = gap[start:end]
            input_window = np.stack([xw, mw, gw], axis=-1)

            xs.append(input_window.reshape(-1))
            ys.append(xw.copy())
            ms.append(mw.copy())

            metadata.append({
                "pixel_id": str(pixel_ids[pixel_idx]),
                "window_index": int(window_idx),
                "start_date": dates[start].strftime("%Y-%m-%d"),
                "end_date": dates[end - 1].strftime("%Y-%m-%d"),
                "start_column_index": int(start),
                "end_column_index_exclusive": int(end),
                "observed_cells": int(mw.sum()),
            })

    if not xs:
        raise ValueError("No non-empty pixel windows were generated.")

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(ms, dtype=np.float32),
        pd.DataFrame(metadata),
        len(starts),
    )


# ---------------------------------------------------------------------
# Model and metrics
# ---------------------------------------------------------------------

class WindowAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        return reconstruction, z


def masked_loss_sum(pred, target, mask):
    return (((pred - target) ** 2) * mask).sum(), mask.sum()


def evaluate(model, loader, device):
    model.eval()
    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    valid_count = 0.0
    latent_batches = []

    with torch.no_grad():
        for xb, yb, mb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)

            pred, latent = model(xb)
            sq_sum, count = masked_loss_sum(pred, yb, mb)

            squared_error_sum += sq_sum.item()
            absolute_error_sum += (
                (torch.abs(pred - yb) * mb).sum().item()
            )
            valid_count += count.item()
            latent_batches.append(latent.cpu().numpy())

    if valid_count <= 0:
        raise ValueError("Evaluation split contains no valid target cells.")

    mse = squared_error_sum / valid_count
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(absolute_error_sum / valid_count),
    }, np.concatenate(latent_batches, axis=0)


def make_loader(X, Y, M, batch_size, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(Y),
        torch.from_numpy(M),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )


def save_latent_outputs(latent, metadata, split_name, out_dir):
    latent_cols = [f"latent_{i+1}" for i in range(latent.shape[1])]
    window_df = metadata.copy()
    for i, col in enumerate(latent_cols):
        window_df[col] = latent[:, i]
    window_df.to_csv(
        out_dir / f"{split_name}_window_latent.csv", index=False
    )

    # Aggregate window embeddings by pixel. Same encoder and latent
    # coordinates are used for train, validation, and test.
    grouped = window_df.groupby("pixel_id", sort=False)[latent_cols]
    mean_df = grouped.mean().add_suffix("_mean")
    std_df = grouped.std(ddof=0).fillna(0.0).add_suffix("_std")
    count_df = grouped.size().rename("n_windows")

    aggregate = pd.concat([mean_df, std_df, count_df], axis=1).reset_index()
    aggregate.to_csv(
        out_dir / f"{split_name}_pixel_latent_aggregated.csv",
        index=False,
    )


def save_reconstructions(model, X, Y, M, metadata, split_name, device, out_dir):
    model.eval()
    loader = make_loader(X, Y, M, BATCH_SIZE, shuffle=False)
    predictions = []

    with torch.no_grad():
        for xb, _, _ in loader:
            pred, _ = model(xb.to(device))
            predictions.append(pred.cpu().numpy())

    pred_all = np.concatenate(predictions, axis=0)
    rows = metadata.copy()
    rows["target_values"] = [json.dumps(row.tolist()) for row in Y]
    rows["reconstructed_values"] = [json.dumps(row.tolist()) for row in pred_all]
    rows["observation_mask"] = [json.dumps(row.astype(int).tolist()) for row in M]
    rows.to_csv(out_dir / f"{split_name}_window_reconstructions.csv", index=False)


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--window-length", type=int, default=WINDOW_LENGTH)
    parser.add_argument("--stride", type=int, default=WINDOW_STRIDE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device()

    for key, path in REQUIRED_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {key}: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    train_ids, train_dates, X_train, M_train = load_pair(
        REQUIRED_FILES["train_x"], REQUIRED_FILES["train_m"], "train"
    )
    val_ids, val_dates, X_val, M_val = load_pair(
        REQUIRED_FILES["val_x"], REQUIRED_FILES["val_m"], "validation"
    )
    test_ids, test_dates, X_test, M_test = load_pair(
        REQUIRED_FILES["test_x"], REQUIRED_FILES["test_m"], "test"
    )

    if not np.array_equal(train_ids, val_ids) or not np.array_equal(train_ids, test_ids):
        raise ValueError("Pixel IDs/order must be identical across splits.")

    if not (train_dates.max() < val_dates.min() < test_dates.min()):
        raise ValueError("Split dates are not strictly chronological.")

    # Remove pixels with no training observations. Their latent values
    # would not be learned from training data and should not be reported.
    train_observed_per_pixel = M_train.sum(axis=1)
    keep = train_observed_per_pixel > 0
    excluded_pixels = train_ids[~keep].tolist()

    if not keep.all():
        print(f"WARNING: excluding {len(excluded_pixels)} pixels with no train observations.")
        train_ids = train_ids[keep]
        X_train, M_train = X_train[keep], M_train[keep]
        X_val, M_val = X_val[keep], M_val[keep]
        X_test, M_test = X_test[keep], M_test[keep]

    print("Device:", device)
    print("Pixels retained:", len(train_ids))
    print("Raw split shapes:", X_train.shape, X_val.shape, X_test.shape)
    print("Window length:", args.window_length, "stride:", args.stride)

    train_data = build_windows(
        X_train, M_train, train_dates, train_ids,
        args.window_length, args.stride
    )
    val_data = build_windows(
        X_val, M_val, val_dates, train_ids,
        args.window_length, args.stride
    )
    test_data = build_windows(
        X_test, M_test, test_dates, train_ids,
        args.window_length, args.stride
    )

    Xtr, Ytr, Mtr, meta_tr, ntr = train_data
    Xva, Yva, Mva, meta_va, nva = val_data
    Xte, Yte, Mte, meta_te, nte = test_data

    print("Window counts per pixel:", {
        "train": ntr, "validation": nva, "test": nte
    })
    print("Pixel-window samples:", {
        "train": len(Xtr), "validation": len(Xva), "test": len(Xte)
    })

    train_loader = make_loader(Xtr, Ytr, Mtr, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(Xva, Yva, Mva, BATCH_SIZE, shuffle=False)
    test_loader = make_loader(Xte, Yte, Mte, BATCH_SIZE, shuffle=False)

    input_dim = args.window_length * 3
    output_dim = args.window_length

    model = WindowAutoencoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        output_dim=output_dim,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history = []
    checkpoint_path = OUT_DIR / "best_window_autoencoder.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sq = 0.0
        train_count = 0.0

        for xb, yb, mb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)

            optimizer.zero_grad()
            pred, _ = model(xb)
            sq_sum, count = masked_loss_sum(pred, yb, mb)
            loss = sq_sum / count.clamp_min(1.0)
            loss.backward()
            optimizer.step()

            train_sq += sq_sum.item()
            train_count += count.item()

        train_mse = train_sq / max(train_count, 1.0)
        val_metrics, _ = evaluate(model, val_loader, device)
        val_mse = val_metrics["mse"]

        history.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": val_mse,
            "validation_rmse": val_metrics["rmse"],
            "validation_mae": val_metrics["mae"],
        })

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            wait = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "seed": args.seed,
                "window_length": args.window_length,
                "stride": args.stride,
                "latent_dim": LATENT_DIM,
                "hidden_dim": HIDDEN_DIM,
                "input_channels": ["standardized_radiance", "observation_mask", "calendar_gap"],
                "target": "standardized_radiance",
                "best_epoch": best_epoch,
                "best_validation_mse": best_val,
            }, checkpoint_path)
        else:
            wait += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | train MSE={train_mse:.6f} "
                f"| validation MSE={val_mse:.6f}"
            )

        if wait >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    # Restore validation-selected checkpoint. Test is evaluated only now.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    val_metrics, val_latent = evaluate(model, val_loader, device)
    test_metrics, test_latent = evaluate(model, test_loader, device)
    _, train_latent = evaluate(model, make_loader(Xtr, Ytr, Mtr, BATCH_SIZE, False), device)

    save_latent_outputs(train_latent, meta_tr, "train", OUT_DIR)
    save_latent_outputs(val_latent, meta_va, "validation", OUT_DIR)
    save_latent_outputs(test_latent, meta_te, "test", OUT_DIR)

    save_reconstructions(model, Xva, Yva, Mva, meta_va, "validation", device, OUT_DIR)
    save_reconstructions(model, Xte, Yte, Mte, meta_te, "test", device, OUT_DIR)

    pd.DataFrame(history).to_csv(OUT_DIR / "training_history.csv", index=False)

    split_manifest = pd.read_csv(REQUIRED_FILES["split"])
    split_manifest.to_csv(OUT_DIR / "input_temporal_split_manifest_copy.csv", index=False)

    report = {
        "experiment": "THESIS_DD2 Temporal Window Representation Autoencoder V3",
        "experiment_type": "temporal representation learning; not forecasting",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "device": str(device),
        "window_length_eligible_dates": args.window_length,
        "window_stride_eligible_dates": args.stride,
        "latent_dim": LATENT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "input_channels": ["standardized_radiance", "observation_mask", "calendar_gap"],
        "reconstruction_target": "standardized_radiance",
        "train_dates": {
            "count": len(train_dates),
            "first": train_dates.min().strftime("%Y-%m-%d"),
            "last": train_dates.max().strftime("%Y-%m-%d"),
        },
        "validation_dates": {
            "count": len(val_dates),
            "first": val_dates.min().strftime("%Y-%m-%d"),
            "last": val_dates.max().strftime("%Y-%m-%d"),
        },
        "test_dates": {
            "count": len(test_dates),
            "first": test_dates.min().strftime("%Y-%m-%d"),
            "last": test_dates.max().strftime("%Y-%m-%d"),
        },
        "pixel_count_retained": int(len(train_ids)),
        "pixel_ids_excluded_no_train_observations": excluded_pixels,
        "window_samples": {
            "train": int(len(Xtr)),
            "validation": int(len(Xva)),
            "test": int(len(Xte)),
        },
        "window_count_per_pixel_before_empty_window_filter": {
            "train": int(ntr),
            "validation": int(nva),
            "test": int(nte),
        },
        "best_epoch": int(best_epoch),
        "best_validation_mse": float(best_val),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "leakage_controls": [
            "Training windows are constructed only from the training split.",
            "Validation windows are constructed only from the validation split.",
            "Test windows are constructed only from the test split.",
            "The same fixed window length and trained encoder are used across splits.",
            "Train-only scaler outputs from the existing preprocessing pipeline are used.",
            "Test metrics are calculated after checkpoint selection."
        ],
        "interpretation_limits": [
            "This is masked window reconstruction, not future forecasting.",
            "Windows are defined over eligible observation dates, not fixed calendar-day intervals.",
            "The calendar-gap channel records elapsed days between eligible dates.",
            "Per-pixel latent summaries aggregate window embeddings; they are not independent samples.",
            "This experiment is VIIRS-only and does not complete the proposed multi-source workflow."
        ],
    }

    with (OUT_DIR / "experiment_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nExperiment complete.")
    print("Best epoch:", best_epoch)
    print("Validation metrics:", val_metrics)
    print("Test metrics:", test_metrics)
    print("Outputs:", OUT_DIR)


if __name__ == "__main__":
    main()
