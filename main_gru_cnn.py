# compare_gru_cnn.py — données data.npy (28224, 883, 1)
# GRU multivarié (capteurs 13, 537, 864) vs CNN univarié (capteur 13)

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import torch

from src.training.train_gru import train_gru
from src.training.train     import train_cnn

# ═══════════════════════════════════════════════════════════
# CONFIG — identique aux autres modèles
# ═══════════════════════════════════════════════════════════
SEED          = 42
T_in          = 12
T_out         = 1
epochs        = 50        # ✅ uniformisé
batch_size    = 64        # ✅ identique
lr            = 1e-3      # ✅ identique
GRU_SENSORS   = [13, 537, 864]
TARGET_SENSOR = 13
OUT           = "results/compare_gru_cnn"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════════
# 1. CHARGEMENT & NORMALISATION
# ═══════════════════════════════════════════════════════════
data = np.load("data/PEMS07/data.npy")   # (28224, 883, 1)
data = data[:, :, 0].copy()              # (28224, 883)

print(f"Shape : {data.shape} | Min : {data.min():.2f} | Max : {data.max():.2f}")

scalers = {}
for i in GRU_SENSORS:
    sc = MinMaxScaler()
    data[:, i] = sc.fit_transform(data[:, i].reshape(-1, 1)).flatten()
    scalers[i] = sc

# ═══════════════════════════════════════════════════════════
# 2. FENÊTRES
# ═══════════════════════════════════════════════════════════
X_gru, y_gru = [], []
X_cnn, y_cnn = [], []

for i in range(len(data) - T_in):
    X_gru.append(data[i:i+T_in, GRU_SENSORS])
    X_cnn.append(data[i:i+T_in, TARGET_SENSOR])
    y_gru.append(data[i+T_in, TARGET_SENSOR])
    y_cnn.append(data[i+T_in, TARGET_SENSOR])

X_gru = np.array(X_gru)
y_gru = np.array(y_gru).reshape(-1, 1)
X_cnn = np.array(X_cnn)
y_cnn = np.array(y_cnn).reshape(-1, 1)

print(f"X_gru : {X_gru.shape} | X_cnn : {X_cnn.shape}")

# ═══════════════════════════════════════════════════════════
# 3. ENTRAÎNEMENT GRU — split 70/10/20
# ═══════════════════════════════════════════════════════════
model_gru, y_pred_gru, y_test_gru, train_losses_gru, val_losses_gru = train_gru(
    X_gru, y_gru, T_out=T_out, epochs=epochs, batch_size=batch_size, lr=lr
)

# ═══════════════════════════════════════════════════════════
# 4. ENTRAÎNEMENT CNN — split 70/10/20
# ═══════════════════════════════════════════════════════════
n         = len(X_cnn)
train_end = int(0.7 * n)
val_end   = int(0.8 * n)

# train_cnn attend un dict splits + features 3D (N, C, T_in)
X_cnn_3d = X_cnn[:, np.newaxis, :]   # (N, 1, T_in)

splits_cnn = {
    "X_train": X_cnn_3d[:train_end],
    "y_train": y_cnn[:train_end],
    "X_val"  : X_cnn_3d[train_end:val_end],
    "y_val"  : y_cnn[train_end:val_end],
    "X_test" : X_cnn_3d[val_end:],
    "y_test" : y_cnn[val_end:],
}

os.makedirs("results/compare_gru_cnn", exist_ok=True)
model_cnn, _ = train_cnn(
    splits_cnn,
    T_in=T_in, T_out=T_out, n_channels=1,
    epochs=epochs, batch_size=batch_size, lr=lr,
    patience=15,
    checkpoint_path="results/compare_gru_cnn/best_cnn.pt",
    seed=SEED
)

device_cnn   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_test_cnn_t = torch.tensor(X_cnn_3d[val_end:], dtype=torch.float32).to(device_cnn)
model_cnn.eval()
with torch.no_grad():
    y_pred_cnn = model_cnn(X_test_cnn_t).cpu().numpy()

y_test_cnn = y_cnn[val_end:]

# ═══════════════════════════════════════════════════════════
# 5. DÉNORMALISATION
# ═══════════════════════════════════════════════════════════
sc13 = scalers[TARGET_SENSOR]

y_test_gru_r = sc13.inverse_transform(y_test_gru)
y_pred_gru_r = sc13.inverse_transform(y_pred_gru)
y_test_cnn_r = sc13.inverse_transform(y_test_cnn)
y_pred_cnn_r = sc13.inverse_transform(y_pred_cnn)

res_gru = y_test_gru_r.flatten() - y_pred_gru_r.flatten()
res_cnn = y_test_cnn_r.flatten() - y_pred_cnn_r.flatten()

# ═══════════════════════════════════════════════════════════
# 6. MÉTRIQUES
# ═══════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true.flatten() != 0
    mape = np.mean(np.abs((y_true.flatten()[mask] - y_pred.flatten()[mask])
                          / y_true.flatten()[mask])) * 100
    ss_res = np.sum((y_true.flatten() - y_pred.flatten()) ** 2)
    ss_tot = np.sum((y_true.flatten() - y_true.mean()) ** 2)
    r2     = 1 - ss_res / ss_tot
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

m_gru = compute_metrics(y_test_gru_r, y_pred_gru_r)
m_cnn = compute_metrics(y_test_cnn_r, y_pred_cnn_r)

print(f"\n{'='*55}")
print(f"  {'Métrique':<10} {'GRU (3 capteurs)':>18} {'CNN (1 capteur)':>16}")
print(f"{'─'*55}")
for k in ["MAE", "RMSE", "MAPE", "R2"]:
    unit = "%" if k == "MAPE" else ("" if k == "R2" else " veh/h")
    print(f"  {k:<10} {m_gru[k]:>17.4f}{unit}  {m_cnn[k]:>14.4f}{unit}")
print(f"{'='*55}\n")

# ═══════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════

# ── Fig 1 : Courbes de loss ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, tl, vl, color) in zip(axes, [
    ("GRU",  train_losses_gru, val_losses_gru, "#2196F3"),
    ("CNN",  [], [], "#F44336"),
]):
    if tl:
        ep = range(1, len(tl)+1)
        ax.plot(ep, tl, label="Train", color=color,   linewidth=2)
        ax.plot(ep, vl, label="Val",   color="black", linewidth=2, linestyle="--")
        best = int(np.argmin(vl)) + 1
        ax.axvline(best, color="green", linestyle=":", linewidth=1.5,
                   label=f"Best={best}")
    ax.set_title(f"Loss — {name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
fig.suptitle("Courbes de Loss — GRU vs CNN", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/01_loss.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 01_loss.png")

# ── Fig 2 : Prédictions comparatives ─────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
N = min(576, len(y_test_gru_r), len(y_test_cnn_r))

axes[0].plot(y_test_gru_r[:N], label="Réel",  color="black",   linewidth=1.2)
axes[0].plot(y_pred_gru_r[:N], label="GRU",   color="#2196F3", linewidth=1.2)
axes[0].set_title(f"GRU Multivarié (MAE={m_gru['MAE']:.2f}, RMSE={m_gru['RMSE']:.2f})")
axes[0].set_ylabel("Débit (veh/h)")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(y_test_cnn_r[:N], label="Réel",  color="black",   linewidth=1.2)
axes[1].plot(y_pred_cnn_r[:N], label="CNN",   color="#F44336", linewidth=1.2)
axes[1].set_title(f"CNN Univarié (MAE={m_cnn['MAE']:.2f}, RMSE={m_cnn['RMSE']:.2f})")
axes[1].set_ylabel("Débit (veh/h)")
axes[1].set_xlabel("Pas de temps")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

fig.suptitle(f"Prédictions GRU vs CNN — Capteur {TARGET_SENSOR}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/02_predictions.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 02_predictions.png")

# ── Fig 3 : Zoom 200 points côte à côte ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
N = min(200, len(y_test_gru_r), len(y_test_cnn_r))

for ax, (name, yt, yp, color) in zip(axes, [
    ("GRU", y_test_gru_r, y_pred_gru_r, "#2196F3"),
    ("CNN", y_test_cnn_r, y_pred_cnn_r, "#F44336"),
]):
    ax.plot(yt[:N], label="Réel",   color="black", linewidth=1.5)
    ax.plot(yp[:N], label=name,     color=color,   linewidth=1.5, linestyle="--")
    ax.set_title(f"{name} — Zoom 200 points")
    ax.set_xlabel("Pas de temps")
    ax.set_ylabel("Débit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT}/03_prediction_zoom.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 03_prediction_zoom.png")

# ── Fig 4 : Scatter Réel vs Prédit ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, yt, yp, color, r2) in zip(axes, [
    ("GRU", y_test_gru_r, y_pred_gru_r, "#2196F3", m_gru["R2"]),
    ("CNN", y_test_cnn_r, y_pred_cnn_r, "#F44336", m_cnn["R2"]),
]):
    ax.scatter(yt, yp, alpha=0.3, s=5, color=color)
    mn, mx = yt.min(), yt.max()
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=1.5, label="Parfait")
    ax.set_title(f"Scatter {name} (R²={r2:.4f})")
    ax.set_xlabel("Réel (veh/h)")
    ax.set_ylabel("Prédit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT}/04_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 04_scatter.png")

# ── Fig 5 : Résidus comparatifs ───────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for ax, (name, res, color) in zip(axes, [
    ("GRU", res_gru, "#2196F3"),
    ("CNN", res_cnn, "#F44336"),
]):
    ax.plot(res, color=color, linewidth=0.8, alpha=0.7)
    ax.axhline(0,          color="black", linewidth=1.0, linestyle="--")
    ax.axhline(res.mean(), color="red",   linewidth=1.2, linestyle="--",
               label=f"μ={res.mean():.2f} | σ={res.std():.2f} veh/h")
    ax.set_title(f"Résidus — {name}")
    ax.set_ylabel("Erreur (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)

axes[1].set_xlabel("Pas de temps")
fig.suptitle("Résidus GRU vs CNN", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/05_residuals.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 05_residuals.png")

# ── Fig 6 : Comparaison métriques (barres) ────────────────
metrics_names = ["MAE", "RMSE", "MAPE"]
gru_vals = [m_gru[k] for k in metrics_names]
cnn_vals = [m_cnn[k] for k in metrics_names]

x = np.arange(len(metrics_names))
w = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - w/2, gru_vals, w, label="GRU", color="#2196F3", alpha=0.85)
bars2 = ax.bar(x + w/2, cnn_vals, w, label="CNN", color="#F44336", alpha=0.85)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.2f}", ha="center", fontsize=10, fontweight="bold")
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.2f}", ha="center", fontsize=10, fontweight="bold")

ax.set_title(f"Comparaison GRU vs CNN — Capteur {TARGET_SENSOR}")
ax.set_xticks(x)
ax.set_xticklabels(metrics_names)
ax.set_ylabel("Valeur")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{OUT}/06_metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 06_metrics_comparison.png")

# ── Résumé final ──────────────────────────────────────────
print(f"\n✅ {OUT}/ — 6 figures générées")
print(f"   GRU → MAE={m_gru['MAE']:.2f} | RMSE={m_gru['RMSE']:.2f} | MAPE={m_gru['MAPE']:.2f}% | R²={m_gru['R2']:.4f}")
print(f"   CNN → MAE={m_cnn['MAE']:.2f} | RMSE={m_cnn['RMSE']:.2f} | MAPE={m_cnn['MAPE']:.2f}% | R²={m_cnn['R2']:.4f}")