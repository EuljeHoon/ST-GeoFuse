# ST-GeoFuse

County-level monthly unemployment forecasting in the U.S. that adds spatial information to a TimesFM base forecast. Each county gets an embedding, the embedding defines a kNN graph of similar counties, and the model corrects the base forecast using the county's own recent errors and its neighbors' states. ST-GeoFuse recomputes the neighbor weights every month; the baselines keep them fixed or ignore neighbors.

## Repository layout

```
colab/                                   Everything needed to run the experiments
  geofuse_01_data_and_eval.ipynb         Data loading, stable/shock periods, metrics, persistence baseline
  geofuse_02_pipeline.ipynb              Full experiment: embeddings, graph, TimesFM, all models, results
  geofuse_03_alphaearth_embeddings.ipynb AlphaEarth county embeddings (Earth Engine) and year-to-year stability
  geofuse_utils.py                       Data, metrics, folds, embeddings, kNN graphs
  geofuse_model.py                       Models, training, evaluation
  geofuse_timesfm.py                     TimesFM and persistence base forecasts
  county_unemployment.csv                Monthly unemployment rate, 3,081 CONUS counties, 1990-01 to 2024-04
  county.geojson                         County boundaries (geographic-neighbor comparison)
figures/                                 Evaluation-plan figure and the script that draws it
reference/                               Original Google PDFM TimesFM notebook the baselines follow
```

## Running on Google Colab

1. Upload the whole `colab/` folder to Google Drive, for example as `MyDrive/geofuse`.
2. Open a notebook from that folder in Colab. If you used a different folder name, change `PROJECT_DIR` in the first code cell.
3. For `geofuse_02_pipeline.ipynb`, start with `BASE_FORECASTER = 'persistence'` and `EMBEDDING_PATH = None` to check that everything runs, then switch to `'timesfm'` on a GPU runtime.

`geofuse_03_alphaearth_embeddings.ipynb` also needs an Earth Engine account and a Cloud project with the Earth Engine API enabled. Its exports go to the Drive folder `geofuse_alphaearth`.

## Running locally

Run the notebooks from inside `colab/`. They read and write files relative to that folder: AlphaEarth CSVs go in `colab/alphaearth/`, and caches and results in `colab/cache/`.

## Data sources

- `county_unemployment.csv` and `county.geojson` come from Google's [population-dynamics](https://github.com/google-research/population-dynamics) repository. The unemployment data originates from the [U.S. Bureau of Labor Statistics](https://www.bls.gov/) via Data Commons.
- AlphaEarth embeddings: [Google Satellite Embedding V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) on Earth Engine.

## Acknowledgements and license

This repository started as a fork of [google-research/population-dynamics](https://github.com/google-research/population-dynamics) (Population Dynamics Foundation Model, [arXiv:2411.07207](https://arxiv.org/abs/2411.07207)). It is distributed under the Apache License 2.0; see `LICENSE`.
