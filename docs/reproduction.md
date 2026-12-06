# Reproducing the temporal analysis

## Private inputs

Run commands from a clean working directory with the package installed. The historical loaders resolve inputs relative to the current working directory. No acquisition credentials are required for the public tests or figures.

For matrix preparation, place these authorized local files under `01_Data/02_Processed_Matrices/scenario_B_original_radiance_2020_2024/`:

- `denpasar_viirs_original_radiance_scenario_B.csv` contains one row per pixel, a leading `pixel_id`, chronological date columns and blanks for missing radiance.
- `denpasar_viirs_validity_mask_scenario_B.csv` has the same identities and date columns, with 0/1 validity matching finite observations.
- `eligible_dates_scenario_B.csv` has a `date` column in the same order.

From the repository root, run `python scripts/prepare_temporal.py` once in a fresh workspace. It creates `01_Data/02_Processed_Matrices/scenario_B_temporal_autoencoder/`. Existing output directories are protected. If that processed dataset is already available, reuse it. It contains train, validation and test standardized matrices, masks, original radiance matrices, a train-only scaling table and a split manifest. Only the training/validation/test standardized matrices and masks are required for the matched evaluator and PCA replay.

## Historical replay

```sh
python -m viirs_ae.pca
python -m viirs_ae.evaluate \
  --observed-checkpoint /path/to/best_window_autoencoder.pt \
  --hidden-checkpoint /path/to/best_v4_a1_denoising_autoencoder.pt \
  --output-root runs/matched
```

The evaluator checks the checkpoint architecture and mask metadata, reconstructs identical withheld windows for both models, and writes a new run with per-pixel and aggregate metrics. Use trusted weights. Private replay outputs are ignored by Git. The original temporal training modules are available through `python -m viirs_ae.observed --help` and `python -m viirs_ae.hidden --help`. They retain the historical training defaults and require the processed split manifest. Evaluation and figure generation require zero neural-network optimizer steps.

## Provenance and release scope

The public code derives from the thesis workspace's Scenario B preprocessing, temporal representation V3, corrected denoising V4-A1, matched-mask evaluation and Stage 42 PCA comparator. Package imports replace working-directory source-file imports. The evaluator accepts checkpoint and output paths; the temporal loader additionally rejects duplicate IDs and dates outside the named split. The original training objectives, activations, window rules, checkpoint keys and scoring masks are preserved.

The `history.csv` validation column uses each model's own selection objective. In the corrected denoising archive the training column was called `train_all_observed_mse`; inspection of the optimizer loop confirmed that it accumulates hidden-cell squared error. The exported aggregate log uses the actual objective. `matched_reconstruction.csv` records a separate common-mask evaluation. Data from 2024 were previously explored and were excluded from model selection.

The thesis workspace also contains geospatial acquisition and boundary audits, spatial experiments, exploratory clustering, historical checkpoints and operational storage tooling. This release selects the reproducible autoencoder components and aggregate evidence. Source rasters, per-pixel matrices, latent exports, geospatial crosswalks, individual reconstructions, model weights, local storage configuration and authentication material are excluded.
