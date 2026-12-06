from pathlib import Path
import json

import numpy as np
import pandas as pd

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================
ROOT = Path.cwd()

INPUT_DIR = (
    ROOT / "01_Data" / "02_Processed_Matrices"
    / "scenario_B_original_radiance_2020_2024"
)

RADIANCE_FILE = (
    INPUT_DIR / "denpasar_viirs_original_radiance_scenario_B.csv"
)
MASK_FILE = INPUT_DIR / "denpasar_viirs_validity_mask_scenario_B.csv"
DATES_FILE = INPUT_DIR / "eligible_dates_scenario_B.csv"

OUTPUT_DIR = (
    ROOT / "01_Data" / "02_Processed_Matrices"
    / "scenario_B_temporal_autoencoder"
)

TRAIN_YEARS = [2020, 2021, 2022]
VALIDATION_YEAR = 2023
TEST_YEAR = 2024

# ============================================================
# 2. VALIDATE INPUT FILES
# ============================================================
for path in [RADIANCE_FILE, MASK_FILE, DATES_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

radiance_df = pd.read_csv(RADIANCE_FILE)
mask_df = pd.read_csv(MASK_FILE)
dates_df = pd.read_csv(DATES_FILE)

if "pixel_id" not in radiance_df.columns:
    raise ValueError("Kolom pixel_id tidak ditemukan.")

if "pixel_id" not in mask_df.columns:
    raise ValueError("Kolom pixel_id tidak ditemukan pada mask.")

if radiance_df["pixel_id"].astype(str).tolist() != (
    mask_df["pixel_id"].astype(str).tolist()
):
    raise ValueError("Urutan pixel_id matriks dan mask tidak sama.")

date_columns = list(radiance_df.columns[1:])

if date_columns != list(mask_df.columns[1:]):
    raise ValueError("Kolom tanggal matriks dan mask tidak sama.")

dates = pd.to_datetime(date_columns, errors="raise")

if dates.duplicated().any():
    raise ValueError("Terdapat tanggal duplikat.")

if not dates.is_monotonic_increasing:
    raise ValueError("Tanggal tidak terurut kronologis.")

if not dates_df["date"].astype(str).tolist() == date_columns:
    # Periksa berdasarkan tanggal kalender jika format berbeda.
    manifest_dates = pd.to_datetime(dates_df["date"], errors="raise")
    if not np.array_equal(manifest_dates.to_numpy(), dates.to_numpy()):
        raise ValueError(
            "Tanggal pada eligible_dates tidak cocok dengan matriks."
        )

pixel_ids = radiance_df["pixel_id"].astype(str).to_numpy()

X = radiance_df.iloc[:, 1:].to_numpy(dtype=np.float64)
M_raw = mask_df.iloc[:, 1:].to_numpy(dtype=np.float64)

if not np.isin(M_raw, [0, 1]).all():
    raise ValueError("Mask harus hanya berisi nilai 0 dan 1.")

M = M_raw.astype(bool)

# Pastikan mask konsisten dengan nilai radiansi.
observed = np.isfinite(X)

if not np.array_equal(observed, M):
    raise ValueError(
        "Mask tidak konsisten dengan nilai radiansi finite."
    )

if np.any(X[M] < 0):
    raise ValueError(
        "Radiansi valid negatif ditemukan. Periksa input sebelum standardisasi."
    )

# ============================================================
# 3. TEMPORAL SPLIT
# ============================================================
years = dates.year.to_numpy()

train_idx = np.isin(years, TRAIN_YEARS)
val_idx = years == VALIDATION_YEAR
test_idx = years == TEST_YEAR

if not (train_idx.any() and val_idx.any() and test_idx.any()):
    raise ValueError("Salah satu split tidak memiliki tanggal.")

if np.any(train_idx & val_idx) or np.any(train_idx & test_idx):
    raise ValueError("Split temporal tumpang tindih.")

# ============================================================
# 4. TRAIN-ONLY PER-PIXEL STANDARDIZATION
# ============================================================
# Mean/std dihitung per piksel dari observasi valid pada tanggal training.
# Validation/test tidak digunakan untuk fitting scaler.
X_train = X[:, train_idx]
M_train = M[:, train_idx]

n_train_observed = M_train.sum(axis=1)

train_mean = np.zeros(X.shape[0], dtype=np.float64)
train_std = np.ones(X.shape[0], dtype=np.float64)

for i in range(X.shape[0]):
    vals = X_train[i, M_train[i]]

    if vals.size == 0:
        # Tidak ada observasi training untuk piksel ini.
        # Mean/std default tidak membuat piksel tersebut layak dipelajari.
        train_mean[i] = 0.0
        train_std[i] = 1.0
    else:
        train_mean[i] = vals.mean()
        std = vals.std(ddof=0)
        train_std[i] = std if std > 0 else 1.0

# Standardisasi dengan parameter training yang sama untuk semua split.
Z = np.full_like(X, np.nan, dtype=np.float64)

for i in range(X.shape[0]):
    valid_i = M[i]
    Z[i, valid_i] = (
        X[i, valid_i] - train_mean[i]
    ) / train_std[i]

# Isi 0 hanya untuk kebutuhan input numerik model.
# Mask tetap wajib digunakan pada reconstruction loss.
Z_filled = np.where(M, Z, 0.0).astype(np.float32)
M_out = M.astype(np.uint8)

# ============================================================
# 5. SAVE SPLITS, MASKS, AND SCALING PARAMETERS
# ============================================================
def save_split(name, selector):
    split_dates = [str(d.date()) for d in dates[selector]]

    z_df = pd.DataFrame(
        Z_filled[:, selector],
        columns=split_dates,
    )
    z_df.insert(0, "pixel_id", pixel_ids)
    z_df.to_csv(
        OUTPUT_DIR / f"{name}_standardized.csv",
        index=False,
    )

    mask_out_df = pd.DataFrame(
        M_out[:, selector],
        columns=split_dates,
    )
    mask_out_df.insert(0, "pixel_id", pixel_ids)
    mask_out_df.to_csv(
        OUTPUT_DIR / f"{name}_mask.csv",
        index=False,
    )

    # Simpan radiansi asli split untuk audit.
    raw_df = pd.DataFrame(
        X[:, selector],
        columns=split_dates,
    )
    raw_df.insert(0, "pixel_id", pixel_ids)
    raw_df.to_csv(
        OUTPUT_DIR / f"{name}_original_radiance.csv",
        index=False,
    )

    return {
        "split": name,
        "dates": int(selector.sum()),
        "first_date": str(dates[selector].min().date()),
        "last_date": str(dates[selector].max().date()),
        "valid_cells": int(M[:, selector].sum()),
        "missing_cells": int((~M[:, selector]).sum()),
        "missing_percent": float((~M[:, selector]).mean() * 100),
    }

split_reports = [
    save_split("train", train_idx),
    save_split("validation", val_idx),
    save_split("test", test_idx),
]

scaling_df = pd.DataFrame({
    "pixel_id": pixel_ids,
    "train_observed_count": n_train_observed,
    "train_mean": train_mean,
    "train_std": train_std,
    "no_training_observations": n_train_observed == 0,
})

scaling_df.to_csv(
    OUTPUT_DIR / "train_only_per_pixel_scaling.csv",
    index=False,
)

# Record exact dates and splits.
split_dates_df = pd.DataFrame({
    "date": [str(d.date()) for d in dates],
    "year": years,
    "split": np.select(
        [train_idx, val_idx, test_idx],
        ["train", "validation", "test"],
        default="UNASSIGNED",
    ),
    "valid_pixel_count": M.sum(axis=0),
    "valid_pixel_percent": M.mean(axis=0) * 100,
})

if (split_dates_df["split"] == "UNASSIGNED").any():
    raise ValueError("Ada tanggal yang tidak masuk split.")

split_dates_df.to_csv(
    OUTPUT_DIR / "temporal_split_manifest.csv",
    index=False,
)

report = {
    "input_matrix": str(RADIANCE_FILE),
    "n_pixels": int(X.shape[0]),
    "n_dates": int(X.shape[1]),
    "split_method": "chronological by calendar year",
    "train_years": TRAIN_YEARS,
    "validation_year": VALIDATION_YEAR,
    "test_year": TEST_YEAR,
    "scaling": (
        "per-pixel mean/std fitted on observed training dates only; "
        "same parameters applied to validation and test"
    ),
    "missing_value_handling": (
        "missing cells filled with zero after standardization; "
        "use corresponding mask to exclude them from reconstruction loss"
    ),
    "constant_training_series": (
        "std set to 1 when training standard deviation is zero"
    ),
    "pixels_without_training_observations": int(
        (n_train_observed == 0).sum()
    ),
    "splits": split_reports,
}

with open(
    OUTPUT_DIR / "preprocessing_report.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

pd.DataFrame(split_reports).to_csv(
    OUTPUT_DIR / "preprocessing_split_summary.csv",
    index=False,
)

print("\nPREPROCESSING TEMPORAL AUTOENCODER SELESAI")
print("Jumlah piksel:", X.shape[0])
print("Jumlah tanggal:", X.shape[1])
print("Output:", OUTPUT_DIR)
print("\nRingkasan split:")
print(pd.DataFrame(split_reports).to_string(index=False))
print(
    "\nPiksel tanpa observasi training:",
    int((n_train_observed == 0).sum()),
)
print("\nCatatan: mask harus digunakan saat menghitung reconstruction loss.")
print("Radiansi asli tidak ditimpa.")
