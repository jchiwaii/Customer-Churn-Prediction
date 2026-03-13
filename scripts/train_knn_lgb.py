"""
KNN neighbor-aggregated features + better-tuned LGB.
Approximates the GNN idea: for each row, find K nearest neighbors
(by categorical similarity) and aggregate their target-encoded features.
This gives tree models the same neighborhood signal the GNN exploits.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb
import warnings, os
warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5
K_NEIGHBORS = 8

# ── Load & FE ─────────────────────────────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")

y = (train["Churn"] == "Yes").astype(int)
train.drop(columns=["Churn", "id"], inplace=True)
test_ids = test["id"].copy()
test.drop(columns=["id"], inplace=True)

n_train = len(train)
all_data = pd.concat([train, test], axis=0, ignore_index=True)

all_data["tenure_bin"] = pd.cut(
    all_data["tenure"],
    bins=[-1, 6, 12, 24, 36, 48, 72, np.inf],
    labels=["0-6m", "6-12m", "1-2yr", "2-3yr", "3-4yr", "4-6yr", "6+yr"]
).astype(str)

crosses = [
    ("Contract", "InternetService"), ("Contract", "tenure_bin"),
    ("PaymentMethod", "Contract"), ("InternetService", "OnlineSecurity"),
    ("InternetService", "TechSupport"), ("InternetService", "OnlineBackup"),
    ("InternetService", "DeviceProtection"), ("Contract", "PaperlessBilling"),
    ("tenure_bin", "InternetService"), ("Contract", "MultipleLines"),
    ("InternetService", "StreamingTV"), ("InternetService", "StreamingMovies"),
    ("SeniorCitizen", "Contract"), ("Partner", "Dependents"),
]
for a, b in crosses:
    all_data[f"{a}__{b}"] = all_data[a].astype(str) + "_" + all_data[b].astype(str)

NUM_COLS  = ["tenure", "MonthlyCharges", "TotalCharges"]
BASE_CATS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
             "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
             "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
             "Contract", "PaperlessBilling", "PaymentMethod"]

cat_cols = [c for c in all_data.columns if c not in NUM_COLS and pd.api.types.is_string_dtype(all_data[c])]

train_fe = all_data.iloc[:n_train].reset_index(drop=True)
test_fe  = all_data.iloc[n_train:].reset_index(drop=True)

# ── Standard target encoding (OOF safe) ──────────────────────────────────────
print("Building target encoding...", flush=True)
global_mean = y.mean()
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

te_train = np.zeros((n_train, len(cat_cols)), dtype=np.float32)
te_test  = np.zeros((len(test_fe), len(cat_cols)), dtype=np.float32)

for ci, col in enumerate(cat_cols):
    fold_maps = []
    for tr_idx, val_idx in skf.split(train_fe, y):
        mapping = y.iloc[tr_idx].groupby(train_fe[col].iloc[tr_idx]).mean()
        te_train[val_idx, ci] = train_fe[col].iloc[val_idx].map(mapping).fillna(global_mean).values
        fold_maps.append(mapping)
    avg_map = pd.concat(fold_maps, axis=1).mean(axis=1)
    te_test[:, ci] = test_fe[col].map(avg_map).fillna(global_mean).values

te_names = [c + "_te" for c in cat_cols]

# ── Build KNN graph (same approach as GNN notebook) ──────────────────────────
# Use OHE of base categoricals + scaled numerics to find similar customers
print("Building KNN graph...", flush=True)
graph_cat  = pd.concat([train_fe[BASE_CATS], test_fe[BASE_CATS]], axis=0, ignore_index=True)
graph_cat  = graph_cat.astype(str)

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
X_graph_cat = ohe.fit_transform(graph_cat)

graph_num = pd.concat([train_fe[NUM_COLS], test_fe[NUM_COLS]], axis=0, ignore_index=True)
scaler = StandardScaler()
X_graph_num = scaler.fit_transform(graph_num.values.astype(np.float32)) * 3.0  # same multiplier as GNN

X_graph = np.hstack([X_graph_cat, X_graph_num]).astype(np.float32)
print(f"  Graph matrix: {X_graph.shape}", flush=True)

# Fit KNN on all data (train + test together, same as GNN)
knn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1, n_jobs=-1, algorithm="ball_tree")
knn.fit(X_graph)
_, neighbor_idx = knn.kneighbors(X_graph)
neighbor_idx = neighbor_idx[:, 1:]  # exclude self

print(f"  Neighbors shape: {neighbor_idx.shape}", flush=True)
del X_graph, X_graph_cat, X_graph_num

# ── KNN neighbor features (OOF safe for train rows) ──────────────────────────
# For each row, aggregate the TE values of its K neighbors.
# For train rows, we use OOF target encoding of neighbors to avoid leakage.
# For test rows, we use the full-data TE encoding of neighbors.
print("Building KNN neighbor features...", flush=True)

# Full TE encoding (for test neighbors and train-neighbor aggregation)
te_all = np.vstack([te_train, te_test])  # Note: te_train here is OOF, te_test is full

# For train, we need OOF-safe neighbor features:
# neighbor might be a train row (use its OOF TE) or test row (use test TE)
# te_all already correctly handles this since te_train = OOF and te_test = full avg

def build_knn_features(row_indices, neighbor_idx, te_all):
    """Average TE values of K neighbors for given row indices."""
    nbrs = neighbor_idx[row_indices]          # [n, K]
    nbr_te = te_all[nbrs]                     # [n, K, n_features]
    return nbr_te.mean(axis=1).astype(np.float32)  # [n, n_features]

train_indices = np.arange(n_train)
test_indices  = np.arange(n_train, n_train + len(test_fe))

knn_train = build_knn_features(train_indices, neighbor_idx, te_all)
knn_test  = build_knn_features(test_indices,  neighbor_idx, te_all)

knn_names = [c + "_knn" for c in cat_cols]
print(f"  KNN feature matrix train: {knn_train.shape}", flush=True)

# ── Final feature matrix ──────────────────────────────────────────────────────
X_train = pd.concat([
    train_fe[NUM_COLS].reset_index(drop=True),
    pd.DataFrame(te_train, columns=te_names),
    pd.DataFrame(knn_train, columns=knn_names),
], axis=1)

X_test = pd.concat([
    test_fe[NUM_COLS].reset_index(drop=True),
    pd.DataFrame(te_test, columns=te_names),
    pd.DataFrame(knn_test, columns=knn_names),
], axis=1)

print(f"Final feature matrix: {X_train.shape}", flush=True)

# ── LightGBM (lower LR, more trees) ─────────────────────────────────────────
print("\n── LightGBM with KNN features ──", flush=True)
lgb_params = dict(
    objective="binary", metric="auc",
    n_estimators=8000, learning_rate=0.01,
    num_leaves=63, max_depth=6,
    min_child_samples=30,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
    lambda_l1=0.05, lambda_l2=0.05,
    random_state=SEED, verbose=-1,
)

oof_knn = np.zeros(n_train)
pred_knn = np.zeros(len(test_fe))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y)):
    m = lgb.LGBMClassifier(**lgb_params)
    m.fit(X_train.iloc[tr_idx], y.iloc[tr_idx],
          eval_set=[(X_train.iloc[val_idx], y.iloc[val_idx])],
          callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(-1)])
    oof_knn[val_idx] = m.predict_proba(X_train.iloc[val_idx])[:, 1]
    pred_knn += m.predict_proba(X_test)[:, 1] / N_FOLDS
    print(f"  Fold {fold+1}: {roc_auc_score(y.iloc[val_idx], oof_knn[val_idx]):.5f}  iter={m.best_iteration_}", flush=True)

print(f"  OOF: {roc_auc_score(y, oof_knn):.5f}", flush=True)
np.save("oof_knn_lgb.npy", oof_knn)
np.save("pred_knn_lgb.npy", pred_knn)

# ── Hill Climb: all models ────────────────────────────────────────────────────
print("\n── Hill Climbing ──", flush=True)
models = {
    "lgb_te":   (np.load("oof_lgb.npy"),     np.load("pred_lgb.npy")),
    "cat_te":   (np.load("oof_cat.npy"),     np.load("pred_cat.npy")),
    "lgb_knn":  (oof_knn,                    pred_knn),
}
for name, (o, _) in models.items():
    print(f"  {name}: {roc_auc_score(y, o):.5f}", flush=True)

oof_mat  = np.column_stack([v[0] for v in models.values()])
pred_mat = np.column_stack([v[1] for v in models.values()])
names    = list(models.keys())

best_i   = max(range(len(names)), key=lambda i: roc_auc_score(y, oof_mat[:, i]))
weights  = np.zeros(len(names))
weights[best_i] = 1.0
ens_oof  = oof_mat[:, best_i].copy()
best_auc = roc_auc_score(y, ens_oof)
print(f"\n  Start: {names[best_i]}  AUC={best_auc:.5f}", flush=True)

for step in range(200):
    improved = False
    for i in range(len(names)):
        for alpha in [0.5, 0.25, 0.1, 0.05]:
            trial = ens_oof * (1 - alpha) + oof_mat[:, i] * alpha
            auc = roc_auc_score(y, trial)
            if auc > best_auc + 1e-5:
                best_auc = auc
                ens_oof  = trial
                weights  = weights * (1 - alpha)
                weights[i] += alpha
                print(f"  step {step}: AUC={best_auc:.5f}  add {names[i]} alpha={alpha}", flush=True)
                improved = True
                break
    if not improved:
        break

weights /= weights.sum()
print(f"\n  Final OOF AUC: {best_auc:.5f}", flush=True)
print("  Weights:", {names[i]: round(weights[i], 4) for i in range(len(names))}, flush=True)

pred_blend = pred_mat @ weights
sub = pd.DataFrame({"id": test_ids, "Churn": pred_blend})
sub.to_csv("submission.csv", index=False)
print(f"\nSaved submission.csv ({sub.shape[0]} rows)", flush=True)
