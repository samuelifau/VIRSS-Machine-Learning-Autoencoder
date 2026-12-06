#!/usr/bin/env python3
"""Matched-mask evaluation of existing VIIRS temporal AE V3 and V4-A1 checkpoints.

Run from THESIS_DD2 project root:
python -m viirs_ae.evaluate

No training is performed. Existing experiment outputs are not modified.
"""
from __future__ import annotations
import argparse
from . import observed as v3
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path.cwd()
V3_CKPT = ROOT / "03_Results/05_Temporal_Representation_AE_V3/run_20261104_094825/best_window_autoencoder.pt"
V4_CKPT = ROOT / "03_Results/38_VIIRS_AE_V4_A1_Denoising_Corrected/run_20261202_145507/best_v4_a1_denoising_autoencoder.pt"
OUT_ROOT = ROOT / "03_Results/39_VIIRS_AE_V3_V4A1_Matched_Mask_Evaluation"
MASK_RATE = 0.15
BASE_SEED = 2026


def fail(message):
    raise RuntimeError(message)


def load_checkpoint(path, label):
    if not path.is_file():
        fail(f"{label} checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def validate_checkpoints(v3, c3, c4):
    expected = {
        "window_length": v3.WINDOW_LENGTH,
        "stride": v3.WINDOW_STRIDE,
        "latent_dim": v3.LATENT_DIM,
        "hidden_dim": v3.HIDDEN_DIM,
    }
    for label, ckpt in (("V3", c3), ("V4-A1", c4)):
        for key, value in expected.items():
            if ckpt.get(key) != value:
                fail(f"{label} metadata mismatch: {key}={ckpt.get(key)!r}; expected {value!r}")
    expected_channels = ["standardized_radiance", "observation_mask", "calendar_gap"]
    if c3.get("input_channels") != expected_channels:
        fail(f"Unexpected V3 input_channels: {c3.get('input_channels')!r}")
    if c3.get("target") != "standardized_radiance":
        fail(f"Unexpected V3 target: {c3.get('target')!r}")
    if float(c4.get("mask_rate", -1)) != MASK_RATE:
        fail(f"V4 mask rate is {c4.get('mask_rate')!r}, expected {MASK_RATE}")


def fixed_corruption(xflat, y, mask, rate, seed, window_length):
    """V4-A1 fixed corruption: hide only originally observed cells."""
    rng = np.random.default_rng(seed)
    x = xflat.reshape(len(y), window_length, 3).copy()
    hidden = np.zeros_like(mask, dtype=np.float32)
    for i in range(len(y)):
        valid = np.flatnonzero(mask[i] > 0.5)
        if valid.size:
            n = min(valid.size, max(1, int(np.ceil(valid.size * rate))))
            hidden[i, rng.choice(valid, size=n, replace=False)] = 1.0
    x[:, :, 0][hidden > 0.5] = 0.0
    x[:, :, 1][hidden > 0.5] = 0.0
    return x.reshape(len(y), -1).astype(np.float32), hidden


def evaluate(model, x_corrupt, y, hidden, meta, device, batch_size):
    ds = TensorDataset(
        torch.from_numpy(x_corrupt.astype(np.float32, copy=False)),
        torch.from_numpy(y.astype(np.float32, copy=False)),
        torch.from_numpy(hidden.astype(np.float32, copy=False)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    total_sq = total_abs = 0.0
    total_n = row_offset = 0
    pixel_acc = {}
    with torch.inference_mode():
        for xb, yb, hb in loader:
            xb, yb, hb = xb.to(device), yb.to(device), hb.to(device)
            pred, _ = model(xb)
            err = pred - yb
            sq_rows = (err.square() * hb).sum(1).cpu().numpy()
            abs_rows = (err.abs() * hb).sum(1).cpu().numpy()
            n_rows = hb.sum(1).cpu().numpy()
            total_sq += float(sq_rows.sum())
            total_abs += float(abs_rows.sum())
            total_n += int(n_rows.sum())
            for j, (sq, ab, n) in enumerate(zip(sq_rows, abs_rows, n_rows)):
                pid = str(meta.iloc[row_offset + j]["pixel_id"])
                acc = pixel_acc.setdefault(pid, [0.0, 0.0, 0])
                acc[0] += float(sq)
                acc[1] += float(ab)
                acc[2] += int(n)
            row_offset += len(yb)
    if row_offset != len(meta):
        fail(f"Metadata alignment error: {row_offset} evaluated windows vs {len(meta)} rows")
    if total_n == 0:
        fail("No artificially hidden cells were selected")
    mse = total_sq / total_n
    summary = {
        "hidden_cell_mse": mse,
        "hidden_cell_rmse": float(np.sqrt(mse)),
        "hidden_cell_mae": total_abs / total_n,
        "hidden_cell_count": total_n,
        "window_count": len(y),
        "pixel_count": int(meta["pixel_id"].astype(str).nunique()),
    }
    rows = []
    for pid, (sq, ab, n) in pixel_acc.items():
        if n:
            rows.append({
                "pixel_id": pid,
                "hidden_cell_count": n,
                "hidden_cell_mse": sq / n,
                "hidden_cell_rmse": float(np.sqrt(sq / n)),
                "hidden_cell_mae": ab / n,
            })
    return summary, pd.DataFrame(rows)


def make_model(v3, ckpt, device):
    model = v3.WindowAutoencoder(
        input_dim=v3.WINDOW_LENGTH * 3,
        hidden_dim=v3.HIDDEN_DIM,
        latent_dim=v3.LATENT_DIM,
        output_dim=v3.WINDOW_LENGTH,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed-checkpoint", type=Path, default=V3_CKPT)
    parser.add_argument("--hidden-checkpoint", type=Path, default=V4_CKPT)
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    c3 = load_checkpoint(args.observed_checkpoint, "V3")
    c4 = load_checkpoint(args.hidden_checkpoint, "V4-A1")
    validate_checkpoints(v3, c3, c4)
    device = v3.choose_device()

    # Match V4-A1: retain pixels with >=1 valid training observation.
    train_ids, _, _, train_mask = v3.load_pair(
        v3.REQUIRED_FILES["train_x"], v3.REQUIRED_FILES["train_m"], "train"
    )
    keep = train_mask.sum(axis=1) > 0
    retained_ids = train_ids[keep]
    if len(retained_ids) == 0:
        fail("No pixels retained by the training-observation filter")

    summary_rows, per_pixel = [], {}
    split_details = {}
    for split, xkey, mkey, seed in (
        ("validation", "val_x", "val_m", BASE_SEED + 1),
        ("test", "test_x", "test_m", BASE_SEED + 2),
    ):
        ids, dates, x0, m0 = v3.load_pair(
            v3.REQUIRED_FILES[xkey], v3.REQUIRED_FILES[mkey], split
        )
        if not np.array_equal(ids, train_ids):
            fail(f"{split}: pixel IDs/order differ from training input")
        x0, m0 = x0[keep], m0[keep]
        x, y, mask, meta, windows_per_pixel = v3.build_windows(
            x0, m0, dates, retained_ids, v3.WINDOW_LENGTH, v3.WINDOW_STRIDE
        )
        x_corrupt, hidden = fixed_corruption(
            x, y, mask, MASK_RATE, seed, v3.WINDOW_LENGTH
        )
        if np.any(hidden > mask):
            fail(f"{split}: hidden mask contains originally missing cells")
        split_details[split] = {
            "window_count": int(len(y)),
            "pixel_count": int(meta["pixel_id"].astype(str).nunique()),
            "hidden_cell_count": int(hidden.sum()),
            "mask_seed": seed,
            "windows_per_pixel_min": int(np.min(windows_per_pixel)),
            "windows_per_pixel_max": int(np.max(windows_per_pixel)),
        }
        per_pixel[split] = {}
        # Identical corrupted inputs, targets, and hidden-cell mask for both models.
        for name, ckpt in (("V3", c3), ("V4_A1", c4)):
            model = make_model(v3, ckpt, device)
            metrics, pixel_metrics = evaluate(
                model, x_corrupt, y, hidden, meta, device, v3.BATCH_SIZE
            )
            summary_rows.append({"split": split, "model": name, **metrics})
            per_pixel[split][name] = pixel_metrics.rename(columns={
                col: f"{name}_{col}" for col in pixel_metrics.columns if col != "pixel_id"
            })
            print(
                f"{split} {name}: hidden MSE={metrics['hidden_cell_mse']:.6f}; "
                f"RMSE={metrics['hidden_cell_rmse']:.6f}; "
                f"MAE={metrics['hidden_cell_mae']:.6f}; n={metrics['hidden_cell_count']}"
            )

    args.output_root.mkdir(parents=True, exist_ok=True)
    out = args.output_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=False, exist_ok=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "matched_mask_summary.csv", index=False)
    joined = []
    for split in ("validation", "test"):
        frame = per_pixel[split]["V3"].merge(
            per_pixel[split]["V4_A1"], on="pixel_id", how="outer"
        )
        frame.insert(0, "split", split)
        joined.append(frame)
    pd.concat(joined, ignore_index=True).to_csv(
        out / "matched_mask_per_pixel.csv", index=False
    )

    report = {
        "experiment": "VIIRS V3 vs V4-A1 matched artificial-mask evaluation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "mask_rate": MASK_RATE,
        "base_seed": BASE_SEED,
        "validation_mask_seed": BASE_SEED + 1,
        "test_mask_seed": BASE_SEED + 2,
        "window_length": int(v3.WINDOW_LENGTH),
        "stride": int(v3.WINDOW_STRIDE),
        "latent_dim": int(v3.LATENT_DIM),
        "hidden_dim": int(v3.HIDDEN_DIM),
        "v3_checkpoint": args.observed_checkpoint.name,
        "v4_checkpoint": args.hidden_checkpoint.name,
        "v3_best_epoch": c3.get("best_epoch"),
        "v4_best_epoch": c4.get("best_epoch"),
        "pixel_retention_rule": "at least one valid training observation",
        "same_corrupted_inputs_targets_and_hidden_mask_for_both_models": True,
        "training_performed": False,
        "split_details": split_details,
        "summary_results": summary_rows,
        "limitations": [
            "Artificial withholding is not equivalent to actual sensor missingness.",
            "This evaluates reconstruction, not forecasting.",
            "It does not establish superior urban representation or multi-source fusion.",
            "V3 and V4-A1 used different training objectives; this is not a controlled architectural ablation.",
        ],
    }
    (out / "matched_mask_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nEvaluation complete. Output:", out)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
