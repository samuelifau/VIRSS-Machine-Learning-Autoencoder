![VIIRS nighttime-light representation learning in Denpasar](docs/figures/banner.svg)

# VIIRS autoencoders for Denpasar

How well can an encoder reconstruct nighttime radiance when valid observations are withheld? This repository reproduces a five-year comparison of a linear window PCA, an observed-cell autoencoder and a denoising autoencoder. The same 598 Denpasar pixels recur in each temporal split. The repository name uses **VIRSS**; the instrument is **VIIRS**, the Visible Infrared Imaging Radiometer Suite.

**Main result.** On the fixed 2023 validation mask, the denoising model reached **1.7042** hidden-cell MSE, compared with **2.0265** for PCA16 and **2.3609** for the observed-cell model. Nighttime illumination provides an indirect measure of urban activity. Reconstruction error alone cannot establish land use, human activity intensity or the quality of a clustering.

## Method and data

![Workflow from screened observations to matched evaluation](docs/figures/workflow.svg)

The historical Scenario B matrices use VNP46A2 nighttime lights. Preprocessing fits each pixel's mean and standard deviation on its observed training dates, then applies those parameters unchanged to later years. Missing values are zero-filled **after** standardization and carry an explicit validity mask. A window spans 32 eligible dates at stride 8; its actual elapsed duration can vary. Each split also includes its final eligible window start. Empty target windows are excluded.

| Split | Calendar period | Eligible dates | Windows per pixel | Windows |
|---|---|---:|---:|---:|
| Training | 2020–2022 | 404 | 48 | 28,704 |
| Validation | 2023 | 175 | 19 | 11,362 |
| Exploratory test | 2024 | 156 | 17 | 10,166 |

## Temporal architecture

![Encoder and decoder for the temporal models](docs/figures/temporal.svg)

Each input interleaves standardized radiance, validity and a calendar-gap feature at 32 positions. Both models use **96 → 64 → 16 → 64 → 32**, ReLU hidden layers, and linear latent and output layers. Both reconstruct radiance only. Pixel representations average clean window embeddings within each split. The archive specifies a 16-dimensional bottleneck; it provides no width-selection experiment establishing optimality.

| Condition | Observed-cell AE (V3) | Hidden-cell AE (corrected V4-A1) |
|---|---|---|
| Training loss | MSE over naturally observed targets | MSE over artificially hidden, originally observed targets |
| Validation selection | Observed-cell MSE | Fixed hidden-cell MSE |
| Recorded epochs / selected epoch | 300 / 297 | 34 / 4 |

Both used Adam, learning rate 0.001, weight decay 0.00001, batch size 256, seed 2026 and patience 30. The denoising model used a nominal 15% masking rate. A separate historical **spatial** encoder treats each date as a sample across pixels. Its definition is in `src/viirs_ae/spatial.py`; the table below describes the temporal experiments only.

![Recorded losses with separate objectives](docs/figures/history.svg)

## Matched reconstruction results

| Model | 2023 validation MSE | 2024 exploratory MSE |
|---|---:|---:|
| Window PCA16 | 2.026533 | 2.567146 |
| Observed-cell AE | 2.360896 | 3.054208 |
| Hidden-cell AE | **1.704194** | **1.979373** |

![Matched hidden-cell errors by method and temporal split](docs/figures/matched.svg)

The evaluator scores identical withheld observations for each method, using seed 2027 for validation and 2028 for test. There are **53,189** and **47,097** hidden window cells, respectively. MSE is in squared standardized radiance units. Overlapping windows can contain the same pixel-date more than once. These cell counts therefore describe evaluation support, not independent replicates. The temporal PCA comparator fits centered, unwhitened full SVD on the **28,704 × 96** training inputs and recovers the 32 radiance coordinates after inverse transformation.

## Multi-source research branch

![Mask-aware B0 architecture with alternative latent widths](docs/figures/multisource.svg)

The primary B0 design has 14 annual features from VIIRS, WorldPop and seasonal Sentinel-2 indices. In the nonlinear mask-aware configuration, 14 values and 14 mask indicators enter a **28 → 32 → {2, 4, 8} → 32 → 14** network with GELU hidden layers. Each candidate uses one latent width. The package includes the model, objectives, paired spatial-block bootstrap and frozen design. Production runner integration, recovery and scientific source validation are pending. **Multi-source research training remains locked.** Electricity is external context only.

## Reproduce the public results

Use a fresh checkout. The reference environment used Python 3.14.7 on macOS arm64. The requirements pin the direct scientific dependencies observed locally; accelerator and library builds can affect floating-point results.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/render_figures.py
```

The tests use small fixtures and published aggregates. The renderer reads the two aggregate CSVs and regenerates the banner, workflow, training histories and matched comparison. The two architecture schematics are included as SVGs. For the private-input contract and checkpoint replay, see [Reproduction guide](docs/reproduction.md). For the files used to derive this release, see [source hashes](evidence/source_manifest.json).

| Directory | Contents |
|---|---|
| `src/viirs_ae/` | Temporal preprocessing utilities, models, matched evaluator, PCA comparator and separate spatial and multi-source components |
| `scripts/` | Scenario B matrix preparation and figure rendering |
| `configs/` | Historical temporal settings, multi-source feature definitions and frozen research design |
| `evidence/` | Aggregate epoch logs, matched scores and source provenance |
| `tests/` | Architecture, temporal split, window, masking and evidence checks |
