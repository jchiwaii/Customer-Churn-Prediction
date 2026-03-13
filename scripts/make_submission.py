import pandas as pd
import numpy as np

# Load predictions
pred_lgb = np.load("pred_lgb.npy")
pred_cat = np.load("pred_cat.npy")
blend = 0.75 * pred_lgb + 0.25 * pred_cat

# Mirror EXACTLY whatever the fresh sample_submission.csv looks like
sample = pd.read_csv("sample_submission.csv")
print("Sample format:")
print(sample.head(3))
print(sample.dtypes)
print()

# Use same column names and types as sample, just replace the target column
id_col   = sample.columns[0]   # first col = ID column
pred_col = sample.columns[1]   # second col = prediction column

sub = pd.DataFrame({
    id_col:   sample[id_col],
    pred_col: blend,
})

sub.to_csv("submission.csv", index=False)
print("Saved submission.csv:")
print(sub.head(3))
print(sub.dtypes)
