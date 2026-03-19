# Kaggle Playground Series — Season 3, Episode 11

Product cost prediction for the [Kaggle Playground Series S3E11](https://www.kaggle.com/competitions/playground-series-s3e11) competition.

## Task

Regression — predict the `cost` of a product given store and product features.

**Metric:** RMSLE (Root Mean Squared Logarithmic Error)

## Results

| Model | RMSLE |
|-------|-------|
| XGBoost (baseline) | 0.302 |
| LightGBM (baseline) | 0.303 |
| XGBoost (tuned) | 0.297 |
| LightGBM (tuned) | 0.297 |
| CatBoost (tuned) | ~0.297 |

## Approach

1. **EDA** — explored distributions, confirmed no missing values or duplicates
2. **Baseline models** — XGBoost and LightGBM with default parameters
3. **Hyperparameter tuning** — `RandomizedSearchCV` with 5-fold CV for XGBoost, LightGBM, and CatBoost
4. **Data augmentation** — merged competition training set with the original source dataset (`train_dataset.csv`), removing duplicates (~411k total samples)
5. **Feature engineering** — created interaction and ratio features:
   - `children*sqft`: total children × store square footage
   - `cars/sqft`: cars per square foot
   - `amenities`: combined store amenity score
   - `children_density_sq`: children-at-home density relative to store size
   - `total_amenities`: sum of all binary amenity flags
   - `total_features`: sum of product attribute flags
6. **Feature selection** — brute-force pairwise combination search to find beneficial interactions
7. **Ensemble** — `VotingRegressor` and `StackingRegressor` combining LightGBM, XGBoost, and CatBoost
8. **Final predictions** — LightGBM on the full training set

## Setup

```bash
pip install -r requirements.txt
```

## Data

Download the competition data from Kaggle and place in the project root:

```
train.csv
test.csv
train_dataset.csv   # original source dataset (linked in competition discussion)
```

Then open and run `model.ipynb`.

## License

MIT
