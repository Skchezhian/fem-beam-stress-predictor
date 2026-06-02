"""
Train the BeamSurrogate model on synthetic FEM dataset.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from models.surrogate import BeamSurrogate

# ── Config ─────────────────────────────────────────────────────────────────────
BATCH_SIZE  = 512
N_EPOCHS    = 100
LR          = 3e-4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH   = Path("data/beam_dataset.csv")
SAVE_DIR    = Path("outputs")
SAVE_DIR.mkdir(exist_ok=True)

print(f"Training on: {DEVICE}")

# ── Load & preprocess data ─────────────────────────────────────────────────────
if not DATA_PATH.exists():
    print("Generating dataset...")
    from data.generate import generate_dataset
    df = generate_dataset(50_000)
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
else:
    df = pd.read_csv(DATA_PATH)

FEATURE_COLS = ["length_m", "width_m", "height_m",
                "youngs_modulus_Pa", "density_kg_m3", "load_N"]
TARGET_COLS  = ["deflection_m", "stress_Pa", "nat_freq_Hz"]

X = df[FEATURE_COLS].values.astype(np.float32)
y = df[TARGET_COLS].values.astype(np.float32)

# Log-transform (inputs span many orders of magnitude)
X_log = np.log(X)
y_log = np.log(y)

X_train, X_val, y_train, y_val = train_test_split(
    X_log, y_log, test_size=0.15, random_state=42
)

def to_loader(X, y, shuffle=True):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X), torch.tensor(y)
    )
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = to_loader(X_train, y_train)
val_loader   = to_loader(X_val, y_val, shuffle=False)

# ── Model ──────────────────────────────────────────────────────────────────────
model = BeamSurrogate().to(DEVICE)
print(f"Parameters: {model.count_parameters():,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LR, epochs=N_EPOCHS,
    steps_per_epoch=len(train_loader)
)
criterion = nn.HuberLoss(delta=0.5)  # robust to outliers

# ── Training ───────────────────────────────────────────────────────────────────
train_losses, val_losses = [], []

for epoch in range(1, N_EPOCHS + 1):
    model.train()
    epoch_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        epoch_loss += loss.item()

    train_losses.append(epoch_loss / len(train_loader))

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            val_loss += criterion(model(xb.to(DEVICE)), yb.to(DEVICE)).item()
    val_losses.append(val_loss / len(val_loader))

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Train: {train_losses[-1]:.4f} | Val: {val_losses[-1]:.4f}")

# ── Evaluation ─────────────────────────────────────────────────────────────────
model.eval()
all_preds, all_true = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        all_preds.append(model(xb.to(DEVICE)).cpu().numpy())
        all_true.append(yb.numpy())

preds_log = np.vstack(all_preds)
true_log  = np.vstack(all_true)
preds_phys = np.exp(preds_log)
true_phys  = np.exp(true_log)

print("\n── Validation Metrics (physical units) ──")
for i, name in enumerate(TARGET_COLS):
    r2   = r2_score(true_phys[:, i], preds_phys[:, i])
    mape = mean_absolute_percentage_error(true_phys[:, i], preds_phys[:, i]) * 100
    print(f"  {name:<20s}  R²={r2:.4f}  MAPE={mape:.2f}%")

# ── Save ───────────────────────────────────────────────────────────────────────
torch.save(model.state_dict(), SAVE_DIR / "beam_surrogate.pt")

# Loss curve
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(train_losses, label="Train"); ax.semilogy(val_losses, label="Val")
ax.set_xlabel("Epoch"); ax.set_ylabel("Huber Loss"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("BeamSurrogate Training Loss")
fig.savefig(SAVE_DIR / "loss_curve.png", dpi=150, bbox_inches="tight")

# Parity plots
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for i, (ax, name) in enumerate(zip(axes, TARGET_COLS)):
    ax.scatter(true_phys[:500, i], preds_phys[:500, i], alpha=0.3, s=5)
    mn, mx = true_phys[:, i].min(), true_phys[:, i].max()
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("FEM (exact)"); ax.set_ylabel("Surrogate")
    ax.set_title(name); ax.grid(alpha=0.3)
fig.suptitle("Surrogate vs FEM Parity Plots", fontweight="bold")
fig.tight_layout()
fig.savefig(SAVE_DIR / "parity_plots.png", dpi=150, bbox_inches="tight")
print(f"\nOutputs saved to {SAVE_DIR}/")
