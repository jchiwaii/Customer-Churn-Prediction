# Kaggle Playground Series S6E3 — Customer Churn Prediction

Competition: https://www.kaggle.com/competitions/playground-series-s6e3
Goal: Predict probability of customer churn (binary classification, AUC metric)

## Results

| Model | OOF AUC |
|---|---|
| LightGBM + target encoding | 0.91633 |
| CatBoost + native categoricals | 0.91568 |
| **Ensemble (LGB 75% + CatBoost 25%)** | **0.91640** |

## Approach

- **Features:** 3 numerics + 30 target-encoded categoricals (16 base + tenure bins + 14 categorical crosses)
- **Key insight:** Features are largely independent (max_depth=1 is optimal for XGB), so target encoding of categoricals matters more than feature interactions
- **Ensemble:** Hill-climbing blend on OOF predictions

## Structure

```
data/           train.csv, test.csv, sample_submission.csv
models/         OOF and test predictions (.npy) for each model
scripts/        Training scripts
submissions/    submission.csv files
```

## Scripts

```bash
cd scripts

# Train LGB + XGB + CatBoost + LR ensemble
python3 solution.py

# Train PyTorch MLP (requires torch, uses MPS on Apple Silicon)
python3 train_mlp.py

# Train LGB with KNN neighbor features
python3 train_knn_lgb.py

# Rebuild submission from cached predictions
python3 make_submission.py
```
