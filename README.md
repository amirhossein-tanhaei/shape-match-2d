# KNN shape classifier using Hu moments

## Run

```bash
pip install -r requirements.txt
python knn_model.py
```

Optional settings:

```bash
python knn_model.py --k 5 --cv-folds 5
```

## Data contract

`data/shape_features.csv` contains one row per labeled shape:

- `sample_id`
- `label`
- `hu_1` through `hu_7` (raw Hu moments)

`data/dataset_split.csv` assigns each sample to `train`, `validation`, or `test`.

The pipeline applies the signed-log Hu transform from `hu_preprocessing.py` and
fits `StandardScaler` on training data only. During cross-validation, the scaler is fitted separately
inside each fold, preventing information from the fold's held-out samples from
leaking into preprocessing.

## Evaluation

- Train metrics are 5-fold stratified out-of-fold predictions.
- Test metrics are calculated on the separate held-out test partition.
- The validation partition is retained but unused in this initial version.
- Metrics, per-class reports, predictions, and confusion matrices are saved
  under `outputs/`.
- The fitted pipeline is saved as `outputs/knn_model.joblib`. Keep `hu_preprocessing.py`
next to `knn_model.py` when loading the saved model.

## Section 4 integration

Section 4 should return a list of dictionaries. Each dictionary contains:

- `shape_id`
- `hu_moments`: a list of seven raw Hu values in the agreed order

Load the saved model with `load_knn_model()` and pass the list to
`predict_shapes()`. The values are passed in memory; no per-image CSV file is
required.
