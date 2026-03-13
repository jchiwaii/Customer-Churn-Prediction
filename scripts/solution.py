import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import warnings
warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5

# ── Load ──────────────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")

y = (train["Churn"] == "Yes").astype(int)
train.drop(columns=["Churn", "id"], inplace=True)
test_ids = test["id"].copy()
test.drop(columns=["id"], inplace=True)

n_train = len(train)
all_data = pd.concat([train, test], axis=0, ignore_index=True)

# ── Feature Engineering ───────────────────────────────────────────────────────
BASE_CATS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Tenure buckets
all_data["tenure_bin"] = pd.cut(
    all_data["tenure"],
    bins=[-1, 6, 12, 24, 36, 48, 72, np.inf],
    labels=["0-6m", "6-12m", "1-2yr", "2-3yr", "3-4yr", "4-6yr", "6+yr"]
).astype(str)

# Categorical crosses (high-signal pairs from competition insights)
crosses = [
    ("Contract", "InternetService"),
    ("Contract", "tenure_bin"),
    ("PaymentMethod", "Contract"),
    ("InternetService", "OnlineSecurity"),
    ("InternetService", "TechSupport"),
    ("InternetService", "OnlineBackup"),
    ("InternetService", "DeviceProtection"),
    ("Contract", "PaperlessBilling"),
    ("tenure_bin", "InternetService"),
    ("Contract", "MultipleLines"),
    ("InternetService", "StreamingTV"),
    ("InternetService", "StreamingMovies"),
    ("SeniorCitizen", "Contract"),
    ("Partner", "Dependents"),
]
cross_cols = []
for a, b in crosses:
    col = f"{a}__{b}"
    all_data[col] = all_data[a].astype(str) + "_" + all_data[b].astype(str)
    cross_cols.append(col)

all_cat_cols = BASE_CATS + ["tenure_bin"] + cross_cols

# Detect string cols regardless of pandas dtype flavor
cat_cols_te = [
    c for c in all_data.columns
    if c not in NUM_COLS and pd.api.types.is_string_dtype(all_data[c])
]
print(f"Cat cols for TE ({len(cat_cols_te)})")

train_fe = all_data.iloc[:n_train].reset_index(drop=True)
test_fe  = all_data.iloc[n_train:].reset_index(drop=True)

# ── Target Encoding (OOF safe) ────────────────────────────────────────────────
global_mean = y.mean()
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

te_train = np.zeros((n_train, len(cat_cols_te)), dtype=np.float32)
te_test  = np.zeros((len(test_fe), len(cat_cols_te)), dtype=np.float32)

for ci, col in enumerate(cat_cols_te):
    fold_maps = []
    for tr_idx, val_idx in skf.split(train_fe, y):
        mapping = y.iloc[tr_idx].groupby(train_fe[col].iloc[tr_idx]).mean()
        te_train[val_idx, ci] = train_fe[col].iloc[val_idx].map(mapping).fillna(global_mean).values
        fold_maps.append(mapping)
    avg_map = pd.concat(fold_maps, axis=1).mean(axis=1)
    te_test[:, ci] = test_fe[col].map(avg_map).fillna(global_mean).values

te_col_names = [c + "_te" for c in cat_cols_te]
te_train_df = pd.DataFrame(te_train, columns=te_col_names)
te_test_df  = pd.DataFrame(te_test,  columns=te_col_names)

# Feature matrices for TE-based models (LGB, XGB, LR)
X_train_te = pd.concat([train_fe[NUM_COLS].reset_index(drop=True), te_train_df], axis=1)
X_test_te  = pd.concat([test_fe[NUM_COLS].reset_index(drop=True),  te_test_df],  axis=1)
print(f"TE feature matrix: {X_train_te.shape}")

# Feature matrix for CatBoost (raw categoricals)
cat_feat_idx = list(range(len(NUM_COLS), len(NUM_COLS) + len(cat_cols_te)))
cb_cat_cols = cat_cols_te  # CatBoost handles these natively

# Encode categoricals as integers for CatBoost
cb_train = train_fe[NUM_COLS + cat_cols_te].copy()
cb_test  = test_fe[NUM_COLS + cat_cols_te].copy()
for c in cat_cols_te:
    # Label encode jointly
    all_vals = pd.concat([cb_train[c], cb_test[c]], ignore_index=True)
    uniq = all_vals.unique()
    mapping = {v: i for i, v in enumerate(uniq)}
    cb_train[c] = cb_train[c].map(mapping).fillna(0).astype(int)
    cb_test[c]  = cb_test[c].map(mapping).fillna(0).astype(int)

print(f"CatBoost matrix: {cb_train.shape}")

# ── OOF arrays ────────────────────────────────────────────────────────────────
oof = {name: np.zeros(n_train) for name in ["lgb", "xgb", "cat", "lr"]}
preds = {name: np.zeros(len(test_fe)) for name in ["lgb", "xgb", "cat", "lr"]}

import os
LGB_OOF_PATH  = "oof_lgb.npy"
LGB_PRED_PATH = "pred_lgb.npy"
XGB_OOF_PATH  = "oof_xgb.npy"
XGB_PRED_PATH = "pred_xgb.npy"
CAT_OOF_PATH  = "oof_cat.npy"
CAT_PRED_PATH = "pred_cat.npy"

# ── Model 1: LightGBM ─────────────────────────────────────────────────────────
print("\n── LightGBM ──")
if os.path.exists(LGB_OOF_PATH) and os.path.exists(LGB_PRED_PATH):
    oof["lgb"]   = np.load(LGB_OOF_PATH)
    preds["lgb"] = np.load(LGB_PRED_PATH)
    print(f"  Loaded cached LGB  OOF: {roc_auc_score(y, oof['lgb']):.5f}")
else:
    lgb_params = dict(
        objective="binary", metric="auc",
        n_estimators=5000, learning_rate=0.02,
        num_leaves=63, max_depth=6,
        min_child_samples=30,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.05, lambda_l2=0.05,
        random_state=SEED, verbose=-1,
    )
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_te, y)):
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(X_train_te.iloc[tr_idx], y.iloc[tr_idx],
              eval_set=[(X_train_te.iloc[val_idx], y.iloc[val_idx])],
              callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(-1)])
        oof["lgb"][val_idx] = m.predict_proba(X_train_te.iloc[val_idx])[:, 1]
        preds["lgb"] += m.predict_proba(X_test_te)[:, 1] / N_FOLDS
        print(f"  Fold {fold+1}: {roc_auc_score(y.iloc[val_idx], oof['lgb'][val_idx]):.5f}  iter={m.best_iteration_}")
    print(f"  OOF: {roc_auc_score(y, oof['lgb']):.5f}")
    np.save(LGB_OOF_PATH,  oof["lgb"])
    np.save(LGB_PRED_PATH, preds["lgb"])

# ── Model 2: XGBoost ──────────────────────────────────────────────────────────
print("\n── XGBoost ──", flush=True)
if os.path.exists(XGB_OOF_PATH) and os.path.exists(XGB_PRED_PATH):
    oof["xgb"]   = np.load(XGB_OOF_PATH)
    preds["xgb"] = np.load(XGB_PRED_PATH)
    print(f"  Loaded cached XGB  OOF: {roc_auc_score(y, oof['xgb']):.5f}", flush=True)
else:
    xgb_params = dict(
        objective="binary:logistic", eval_metric="auc",
        n_estimators=3000, learning_rate=0.05,
        max_depth=5, min_child_weight=30,
        subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05,
        random_state=SEED, tree_method="hist", device="cpu",
        verbosity=0, early_stopping_rounds=100,
        nthread=4,
    )
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_te, y)):
        m = xgb.XGBClassifier(**xgb_params)
        m.fit(X_train_te.iloc[tr_idx], y.iloc[tr_idx],
              eval_set=[(X_train_te.iloc[val_idx], y.iloc[val_idx])],
              verbose=False)
        oof["xgb"][val_idx] = m.predict_proba(X_train_te.iloc[val_idx])[:, 1]
        preds["xgb"] += m.predict_proba(X_test_te)[:, 1] / N_FOLDS
        print(f"  Fold {fold+1}: {roc_auc_score(y.iloc[val_idx], oof['xgb'][val_idx]):.5f}  iter={m.best_iteration}", flush=True)
    print(f"  OOF: {roc_auc_score(y, oof['xgb']):.5f}", flush=True)
    np.save(XGB_OOF_PATH,  oof["xgb"])
    np.save(XGB_PRED_PATH, preds["xgb"])

# ── Model 3: CatBoost ─────────────────────────────────────────────────────────
print("\n── CatBoost ──", flush=True)
if os.path.exists(CAT_OOF_PATH) and os.path.exists(CAT_PRED_PATH):
    oof["cat"]   = np.load(CAT_OOF_PATH)
    preds["cat"] = np.load(CAT_PRED_PATH)
    print(f"  Loaded cached CatBoost  OOF: {roc_auc_score(y, oof['cat']):.5f}", flush=True)
else:
    cb_params = dict(
        iterations=3000, learning_rate=0.05,
        depth=6, l2_leaf_reg=3,
        random_strength=1, bagging_temperature=1,
        border_count=64,
        loss_function="Logloss", eval_metric="AUC",
        cat_features=cat_feat_idx,
        random_seed=SEED, verbose=0,
        early_stopping_rounds=100,
        thread_count=4,
    )
    for fold, (tr_idx, val_idx) in enumerate(skf.split(cb_train, y)):
        m = cb.CatBoostClassifier(**cb_params)
        m.fit(cb_train.iloc[tr_idx], y.iloc[tr_idx],
              eval_set=(cb_train.iloc[val_idx], y.iloc[val_idx]))
        oof["cat"][val_idx] = m.predict_proba(cb_train.iloc[val_idx])[:, 1]
        preds["cat"] += m.predict_proba(cb_test)[:, 1] / N_FOLDS
        print(f"  Fold {fold+1}: {roc_auc_score(y.iloc[val_idx], oof['cat'][val_idx]):.5f}  iter={m.best_iteration_}", flush=True)
    print(f"  OOF: {roc_auc_score(y, oof['cat']):.5f}", flush=True)
    np.save(CAT_OOF_PATH,  oof["cat"])
    np.save(CAT_PRED_PATH, preds["cat"])

# ── Model 4: Logistic Regression ──────────────────────────────────────────────
print("\n── Logistic Regression ──", flush=True)
for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_te, y)):
    m = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=SEED)
    m.fit(X_train_te.iloc[tr_idx], y.iloc[tr_idx])
    oof["lr"][val_idx] = m.predict_proba(X_train_te.iloc[val_idx])[:, 1]
    preds["lr"] += m.predict_proba(X_test_te)[:, 1] / N_FOLDS
    print(f"  Fold {fold+1}: {roc_auc_score(y.iloc[val_idx], oof['lr'][val_idx]):.5f}", flush=True)
print(f"  OOF: {roc_auc_score(y, oof['lr']):.5f}", flush=True)

# ── Hill Climbing Ensemble ────────────────────────────────────────────────────
print("\n── Hill Climbing ──")
model_names = list(oof.keys())
oof_mat  = np.column_stack([oof[n]  for n in model_names])
pred_mat = np.column_stack([preds[n] for n in model_names])

# Print individual AUCs
for i, n in enumerate(model_names):
    print(f"  {n}: {roc_auc_score(y, oof_mat[:, i]):.5f}")

# Start from best single model
best_single = max(range(len(model_names)), key=lambda i: roc_auc_score(y, oof_mat[:, i]))
weights = np.zeros(len(model_names))
weights[best_single] = 1.0
ensemble_oof = oof_mat[:, best_single].copy()
best_auc = roc_auc_score(y, ensemble_oof)
print(f"\n  Start: {model_names[best_single]} AUC={best_auc:.5f}")

TOL = 1e-5
for step in range(200):
    improved = False
    for i in range(len(model_names)):
        for alpha in [0.5, 0.25, 0.1, 0.05]:
            trial = ensemble_oof * (1 - alpha) + oof_mat[:, i] * alpha
            auc = roc_auc_score(y, trial)
            if auc > best_auc + TOL:
                best_auc = auc
                ensemble_oof = trial
                weights = weights * (1 - alpha)
                weights[i] += alpha
                print(f"  step {step}: AUC={best_auc:.5f} add {model_names[i]} alpha={alpha}")
                improved = True
                break
    if not improved:
        break

weights /= weights.sum()
print(f"\n  Final OOF AUC: {best_auc:.5f}")
print("  Weights:", {model_names[i]: round(weights[i], 4) for i in range(len(model_names))})

pred_blend = pred_mat @ weights
sub = pd.DataFrame({"id": test_ids, "Churn": pred_blend})
sub.to_csv("submission.csv", index=False)
print(f"\nSaved submission.csv ({sub.shape[0]} rows)")
print(sub.describe())
