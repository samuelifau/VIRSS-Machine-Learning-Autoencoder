"""Replay the Stage 42 full-SVD window comparator on private input matrices."""
import numpy as np
from sklearn.decomposition import PCA

from . import observed
from .evaluate import BASE_SEED, MASK_RATE, fixed_corruption


def windows(split, key):
    ids, dates, values, mask = observed.load_pair(
        observed.REQUIRED_FILES[key + "_x"], observed.REQUIRED_FILES[key + "_m"], split
    )
    x, y, m, _, _ = observed.build_windows(
        values, mask, dates, ids, observed.WINDOW_LENGTH, observed.WINDOW_STRIDE
    )
    return ids, x, y, m


def main():
    ids, train, _, _ = windows("train", "train")
    model = PCA(n_components=16, svd_solver="full").fit(train.astype(float))
    for split, key, seed in [("validation", "val", BASE_SEED + 1), ("test", "test", BASE_SEED + 2)]:
        current_ids, x, y, mask = windows(split, key)
        if not np.array_equal(ids, current_ids):
            raise ValueError("Pixel identities or order differ across splits.")
        corrupted, hidden = fixed_corruption(x, y, mask, MASK_RATE, seed, observed.WINDOW_LENGTH)
        estimate = model.inverse_transform(model.transform(corrupted.astype(float)))[:, ::3]
        selected = hidden.astype(bool)
        mse = np.square(y[selected] - estimate[selected]).mean()
        print(f"{split}: hidden cells={selected.sum()}, MSE={mse:.9f}")


if __name__ == "__main__":
    main()
