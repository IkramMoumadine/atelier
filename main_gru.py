# main_gru.py — données data.npy (28224, 883, 1)
# Génère toutes les figures et sauvegarde le modèle

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import torch

from src.training.train_gru import train_gru

# ═══════════════════════════════════════════════════════════
# CONFIG — identique aux autres modèles
# ═══════════════════════════════════════════════════════════
SEED             = 42
T_in             = 12
T_out            = 1
selected_sensors = [13, 537, 864]
target_sensor    = 13
epochs           = 50
batch_size       = 64
lr               = 1e-3
OUT              = "results/gru"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════════
# 1. CHARGEMENT & NORMALISATION
# ═══════════════════════════════════════════════════════════
data_raw = np.load("data/PEMS07/data.npy")   # (28224, 883, 1)
data     = data_raw[:, :, 0].copy()           # (28224, 883)

print(f"Shape : {data.shape} | Min : {data.min():.2f} | Max : {data.max():.2f}")

scalers = {}
for i in selected_sensors:
    sc = MinMaxScaler()
    data[:, i] = sc.fit_transform(data[:, i].reshape(-1, 1)).flatten()
    scalers[i] = sc

# ═══════════════════════════════════════════════════════════
# 2. FENÊTRES MULTIVARIÉES
# ═══════════════════════════════════════════════════════════
X, y = [], []
for i in range(len(data) - T_in):
    X.append(data[i:i+T_in, selected_sensors])
    y.append(data[i+T_in, target_sensor])

X = np.array(X)            # (N, T_in, 3)
y = np.array(y).reshape(-1, 1)

print(f"X : {X.shape} | y : {y.shape}")

# ═══════════════════════════════════════════════════════════
# 3. ENTRAÎNEMENT
# ═══════════════════════════════════════════════════════════
model, y_pred, y_test, train_losses, val_losses = train_gru(
    X, y, T_out=T_out, epochs=epochs, batch_size=batch_size, lr=lr
)

# ── Sauvegarde modèle ──
torch.save(model.state_dict(), f"{OUT}/best_model.pt")
print(f"✅ Modèle sauvegardé → {OUT}/best_model.pt")

# ═══════════════════════════════════════════════════════════
# 4. DÉNORMALISATION (capteur 13)
# ═══════════════════════════════════════════════════════════
sc13      = scalers[target_sensor]
y_test_r  = sc13.inverse_transform(y_test)
y_pred_r  = sc13.inverse_transform(y_pred)
residuals = y_test_r.flatten() - y_pred_r.flatten()

# ═══════════════════════════════════════════════════════════
# 5. MÉTRIQUES
# ═══════════════════════════════════════════════════════════
mae  = mean_absolute_error(y_test_r, y_pred_r)
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
mask = y_test_r.flatten() != 0
mape = np.mean(np.abs((y_test_r.flatten()[mask] - y_pred_r.flatten()[mask])
                      / y_test_r.flatten()[mask])) * 100
ss_res = np.sum((y_test_r.flatten() - y_pred_r.flatten()) ** 2)
ss_tot = np.sum((y_test_r.flatten() - y_test_r.mean()) ** 2)
r2     = 1 - ss_res / ss_tot

print(f"\n{'='*50}")
print(f"  MÉTRIQUES GRU — Capteur {target_sensor} (dénormalisé)")
print(f"{'='*50}")
print(f"  MAE  : {mae:.4f} veh/h")
print(f"  RMSE : {rmse:.4f} veh/h")
print(f"  MAPE : {mape:.2f} %")
print(f"  R²   : {r2:.4f}")
print(f"{'='*50}\n")

# ═══════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════

# ── Fig 1 : Courbe de loss train/val ──────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ep = range(1, len(train_losses) + 1)
ax.plot(ep, train_losses, label="Train Loss", color="#2196F3", linewidth=2)
ax.plot(ep, val_losses,   label="Val Loss",   color="#F44336", linewidth=2, linestyle="--")
best_ep = int(np.argmin(val_losses)) + 1
ax.axvline(best_ep, color="green", linestyle=":", linewidth=1.5,
           label=f"Best epoch={best_ep} (val={min(val_losses):.6f})")
ax.set_title(f"Courbe de Loss — GRU Multivarié (capteurs {selected_sensors})")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/01_loss.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 01_loss.png")

# ── Fig 2 : Prédictions complètes ─────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
N = min(576, len(y_test_r))
ax.plot(y_test_r[:N], label="Réel",   color="black",   linewidth=1.2, alpha=0.8)
ax.plot(y_pred_r[:N], label="Prédit", color="#2196F3",  linewidth=1.2, alpha=0.85)
ax.set_title(f"GRU — Prédictions capteur {target_sensor} (dénormalisé)")
ax.set_xlabel("Pas de temps")
ax.set_ylabel("Débit (veh/h)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/02_predictions.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 02_predictions.png")

# ── Fig 3 : Zoom 200 points ───────────────────────────────
fig, ax = plt.subplots(figsize=(12, 4))
N = min(200, len(y_test_r))
ax.plot(y_test_r[:N], label="Réel",   color="black",  linewidth=1.5)
ax.plot(y_pred_r[:N], label="Prédit", color="#F44336", linewidth=1.5, linestyle="--")
ax.set_title(f"GRU — Zoom 200 premiers points (capteur {target_sensor})")
ax.set_xlabel("Pas de temps")
ax.set_ylabel("Débit (veh/h)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/03_prediction_zoom.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 03_prediction_zoom.png")

# ── Fig 4 : Scatter Réel vs Prédit ────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test_r, y_pred_r, alpha=0.3, s=5, color="#2196F3")
mn, mx = y_test_r.min(), y_test_r.max()
ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Parfait")
ax.set_title(f"Scatter Réel vs Prédit — GRU (R²={r2:.4f})")
ax.set_xlabel("Réel (veh/h)")
ax.set_ylabel("Prédit (veh/h)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/04_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 04_scatter.png")

# ── Fig 5 : Résidus dans le temps ─────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(residuals, color="#9C27B0", linewidth=0.8, alpha=0.7)
ax.axhline(0,               color="black", linewidth=1.0, linestyle="--")
ax.axhline(residuals.mean(), color="red",   linewidth=1.2, linestyle="--",
           label=f"μ = {residuals.mean():.2f} veh/h")
ax.set_title(f"Résidus GRU dans le temps (σ={residuals.std():.2f} veh/h)")
ax.set_xlabel("Pas de temps")
ax.set_ylabel("Erreur (veh/h)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/05_residuals.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 05_residuals.png")

# ── Fig 6 : Distribution des résidus ──────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(residuals, bins=60, color="#2196F3", alpha=0.7, edgecolor="white")
ax.axvline(0,               color="black", linewidth=1.5, linestyle="--")
ax.axvline(residuals.mean(), color="red",   linewidth=1.5, linestyle="--",
           label=f"μ = {residuals.mean():.2f}")
ax.set_title("Distribution des résidus — GRU")
ax.set_xlabel("Erreur (veh/h)")
ax.set_ylabel("Fréquence")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/06_residuals_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 06_residuals_distribution.png")

# ── Fig 7 : ACF des résidus ───────────────────────────────
from statsmodels.graphics.tsaplots import plot_acf
fig, ax = plt.subplots(figsize=(10, 4))
plot_acf(residuals, lags=48, ax=ax, color="#2196F3", alpha=0.05)
ax.set_title("ACF Résidus — GRU (lags 0–48)")
ax.set_xlabel("Lag")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/07_residuals_acf.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 07_residuals_acf.png")

# ── Fig 8 : MAE par heure ─────────────────────────────────
n         = len(X)
val_end   = int(0.8 * n)
n_test    = len(y_test_r)
ts_start  = val_end % 288
hours     = np.array([(ts_start + i) % 288 // 12 for i in range(n_test)])

mae_by_hour = []
for h in range(24):
    idx = hours == h
    if idx.sum() > 0:
        mae_by_hour.append(mean_absolute_error(
            y_test_r.flatten()[idx], y_pred_r.flatten()[idx]))
    else:
        mae_by_hour.append(0)

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(range(24), mae_by_hour, color="#F44336", alpha=0.8, edgecolor="white")
ax.set_title(f"MAE par heure — GRU (capteur {target_sensor})")
ax.set_xlabel("Heure")
ax.set_ylabel("MAE (veh/h)")
ax.set_xticks(range(24))
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{OUT}/08_mae_by_hour.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 08_mae_by_hour.png")

# ── Fig 9 : Q-Q Plot ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
(osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
ax.scatter(osm, osr, alpha=0.4, s=5, color="#2196F3")
ax.plot(osm, slope * np.array(osm) + intercept, "r--", linewidth=1.5)
ax.set_title(f"Q-Q Plot Résidus — GRU (R={r:.3f})")
ax.set_xlabel("Quantiles théoriques")
ax.set_ylabel("Quantiles observés")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/09_qq_residuals.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 09_qq_residuals.png")

# ── Fig 10 : GRU vs Baseline ──────────────────────────────
baseline_mae  = mean_absolute_error(y_test_r[1:], y_test_r[:-1])
baseline_rmse = np.sqrt(mean_squared_error(y_test_r[1:], y_test_r[:-1]))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, (metric_name, gru_val, base_val) in zip(axes, [
    ("MAE (veh/h)",  mae,  baseline_mae),
    ("RMSE (veh/h)", rmse, baseline_rmse),
]):
    bars = ax.bar(["Baseline", "GRU"], [base_val, gru_val],
                  color=["#9E9E9E", "#2196F3"], alpha=0.85, edgecolor="white")
    ax.set_title(metric_name)
    ax.set_ylabel(metric_name)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, v in zip(bars, [base_val, gru_val]):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")

fig.suptitle(f"GRU vs Baseline — Capteur {target_sensor}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/10_error_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ 10_error_comparison.png")

# ── Résumé final ──────────────────────────────────────────
print(f"\n{'='*50}")
print(f"✅ {OUT}/ — 10 figures générées")
print(f"   MAE={mae:.2f} | RMSE={rmse:.2f} | MAPE={mape:.2f}% | R²={r2:.4f}")
print(f"{'='*50}")