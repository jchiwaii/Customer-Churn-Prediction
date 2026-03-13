"""
PyTorch MLP with categorical embeddings for churn prediction.
Uses MPS (Apple Silicon GPU) for acceleration.
Saves oof_mlp.npy and pred_mlp.npy, then re-runs hill climbing
with LGB + CatBoost + MLP to update submission.csv.
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings, os
warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}")

np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Load & FE (same as solution.py) ──────────────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")

y = (train["Churn"] == "Yes").astype(int).values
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

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in all_data.columns if c not in NUM_COLS and pd.api.types.is_string_dtype(all_data[c])]

train_fe = all_data.iloc[:n_train].reset_index(drop=True)
test_fe  = all_data.iloc[n_train:].reset_index(drop=True)

# ── Encode categoricals as integers ──────────────────────────────────────────
cat_codes_train = np.zeros((n_train, len(cat_cols)), dtype=np.int64)
cat_codes_test  = np.zeros((len(test_fe), len(cat_cols)), dtype=np.int64)
cardinalities   = []

for ci, col in enumerate(cat_cols):
    all_vals = pd.concat([train_fe[col], test_fe[col]], ignore_index=True)
    uniq = all_vals.unique()
    mapping = {v: i for i, v in enumerate(uniq)}
    cat_codes_train[:, ci] = train_fe[col].map(mapping).fillna(0).astype(int).values
    cat_codes_test[:, ci]  = test_fe[col].map(mapping).fillna(0).astype(int).values
    cardinalities.append(len(mapping))

# Normalize numerics (fit on train only)
scaler = StandardScaler()
num_train = scaler.fit_transform(train_fe[NUM_COLS].values.astype(np.float32))
num_test  = scaler.transform(test_fe[NUM_COLS].values.astype(np.float32))

print(f"Cat features: {len(cat_cols)}, Num features: {len(NUM_COLS)}")
print(f"Cardinalities: {cardinalities}")

# ── Dataset ───────────────────────────────────────────────────────────────────
class ChurnDataset(Dataset):
    def __init__(self, num, cat, labels=None):
        self.num  = torch.tensor(num, dtype=torch.float32)
        self.cat  = torch.tensor(cat, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32) if labels is not None else None

    def __len__(self):
        return len(self.num)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.num[idx], self.cat[idx], self.labels[idx]
        return self.num[idx], self.cat[idx]

# ── Model ─────────────────────────────────────────────────────────────────────
class ChurnMLP(nn.Module):
    def __init__(self, num_in, cardinalities, hidden=256, dropout=0.3):
        super().__init__()
        # Categorical embeddings
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, min(50, (card + 1) // 2))
            for card in cardinalities
        ])
        emb_dim = sum(min(50, (c + 1) // 2) for c in cardinalities)
        in_dim = num_in + emb_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout / 2),

            nn.Linear(hidden // 2, 1),
        )

    def forward(self, num, cat):
        embs = [e(cat[:, i]) for i, e in enumerate(self.embeddings)]
        x = torch.cat([num] + embs, dim=1)
        return self.net(x).squeeze(-1)

def train_epoch(model, loader, optimizer, scaler_amp, device):
    model.train()
    total_loss = 0
    for num, cat, labels in loader:
        num, cat, labels = num.to(device), cat.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cpu" if device == "cpu" else device, enabled=False):
            logits = model(num, cat)
            # Label smoothing
            smooth = labels * 0.98 + 0.01
            loss = F.binary_cross_entropy_with_logits(logits, smooth)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        num, cat = batch[0].to(device), batch[1].to(device)
        logits = model(num, cat)
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds)

# ── Cross-validation ──────────────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_mlp  = np.zeros(n_train, dtype=np.float32)
pred_mlp = np.zeros(len(test_fe), dtype=np.float32)

test_ds     = ChurnDataset(num_test, cat_codes_test)
test_loader = DataLoader(test_ds, batch_size=4096, shuffle=False, num_workers=0)

for fold, (tr_idx, val_idx) in enumerate(skf.split(num_train, y)):
    print(f"\n── Fold {fold+1}/{N_FOLDS} ──", flush=True)

    tr_ds  = ChurnDataset(num_train[tr_idx], cat_codes_train[tr_idx], y[tr_idx])
    val_ds = ChurnDataset(num_train[val_idx], cat_codes_train[val_idx], y[val_idx])

    tr_loader  = DataLoader(tr_ds,  batch_size=2048, shuffle=True,  num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=4096, shuffle=False, num_workers=0)

    model = ChurnMLP(len(NUM_COLS), cardinalities, hidden=256, dropout=0.3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)

    best_auc, best_state, patience, bad = 0.0, None, 8, 0
    scaler_amp = None  # MPS doesn't support GradScaler

    for epoch in range(1, 51):
        loss = train_epoch(model, tr_loader, optimizer, scaler_amp, DEVICE)
        scheduler.step()

        val_preds = predict(model, val_loader, DEVICE)
        auc = roc_auc_score(y[val_idx], val_preds)

        if auc > best_auc + 1e-5:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if epoch % 5 == 0 or bad == 0:
            print(f"  epoch {epoch:02d} | loss {loss:.4f} | val_auc {auc:.5f}{'*' if bad==0 else ''}", flush=True)

        if epoch >= 15 and bad >= patience:
            print(f"  Early stop at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    oof_mlp[val_idx] = predict(model, val_loader, DEVICE)
    pred_mlp += predict(model, test_loader, DEVICE) / N_FOLDS
    print(f"  Best AUC: {best_auc:.5f}", flush=True)

    del model, optimizer, scheduler
    if DEVICE == "mps":
        torch.mps.empty_cache()

cv_auc = roc_auc_score(y, oof_mlp)
print(f"\nMLP OOF AUC: {cv_auc:.5f}", flush=True)
np.save("oof_mlp.npy", oof_mlp)
np.save("pred_mlp.npy", pred_mlp)

# ── Hill Climb: LGB + CatBoost + MLP ─────────────────────────────────────────
print("\n── Hill Climbing: LGB + CatBoost + MLP ──", flush=True)
oof_lgb  = np.load("oof_lgb.npy")
pred_lgb = np.load("pred_lgb.npy")
oof_cat  = np.load("oof_cat.npy")
pred_cat = np.load("pred_cat.npy")

y_full = (pd.read_csv("train.csv")["Churn"] == "Yes").astype(int).values

models = {"lgb": (oof_lgb, pred_lgb), "cat": (oof_cat, pred_cat), "mlp": (oof_mlp, pred_mlp)}
for name, (o, _) in models.items():
    print(f"  {name}: {roc_auc_score(y_full, o):.5f}", flush=True)

oof_mat  = np.column_stack([v[0] for v in models.values()])
pred_mat = np.column_stack([v[1] for v in models.values()])
names    = list(models.keys())

best_i   = max(range(len(names)), key=lambda i: roc_auc_score(y_full, oof_mat[:, i]))
weights  = np.zeros(len(names))
weights[best_i] = 1.0
ens_oof  = oof_mat[:, best_i].copy()
best_auc = roc_auc_score(y_full, ens_oof)
print(f"\n  Start: {names[best_i]}  AUC={best_auc:.5f}", flush=True)

for step in range(200):
    improved = False
    for i in range(len(names)):
        for alpha in [0.5, 0.25, 0.1, 0.05]:
            trial = ens_oof * (1 - alpha) + oof_mat[:, i] * alpha
            auc = roc_auc_score(y_full, trial)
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
