"""
main_cnn_arima.py
=================
Pipeline hybride CNN-1D + ARIMA rolling forecast sur résidus.

Problème de l'approche statique :
  ARIMA prédit out-of-sample → prédictions convergent vers 0
  après quelques pas → correction quasi-nulle.

Solution : ARIMA rolling forecast
  À chaque pas t du test :
    1. Historique = résidus_train + résidus_test[:t] (connus)
    2. ARIMA fit sur cet historique
    3. forecast(1) = correction du prochain pas
  → ARIMA reste ancré dans le présent à chaque étape.

Paramètre ROLLING_N_MAX : nb de points du test à traiter.
  500 ≈ 42h de trafic, prend ~2-5 min sur CPU.
  Augmente jusqu'à len(test) pour l'évaluation complète.
"""

import os
import warnings
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics             import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
os.makedirs("results/cnn_arima", exist_ok=True)

from src.data.load_data      import load_pems07
from src.data.preprocessing  import (normalize_single_sensor,
                                     build_temporal_features,
                                     create_windows, temporal_split)
from src.training.train      import train_cnn

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparamètres
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH        = "data/PEMS07/data.npy"
SENSOR_IDX       = 13
T_IN             = 12
T_OUT            = 1
N_CHANNELS       = 5
INTERVAL_MINUTES = 5
EPOCHS           = 50
BATCH_SIZE       = 64
LR               = 1e-3
DROPOUT          = 0.3
PATIENCE         = 10
CHECKPOINT       = "results/cnn_arima/best_cnn_model.pt"
SEED             = 42

ARIMA_ORDER   = (6, 0, 3)   # d=0 : résidus déjà stationnaires
ROLLING_N_MAX = 500          # points du test à traiter en rolling
                             # ↑ augmente pour évaluation complète (plus lent)

# ─────────────────────────────────────────────────────────────────────────────
# 1-4. Chargement → split
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("ÉTAPES 1-4 — Données, normalisation, fenêtres, split")
print("=" * 60)

data       = load_pems07(FILE_PATH)
sensor_raw = data[:, SENSOR_IDX]
print(f"Capteur {SENSOR_IDX} — min={sensor_raw.min():.1f} | "
      f"max={sensor_raw.max():.1f} | mean={sensor_raw.mean():.1f} veh/h")

data_norm, scaler = normalize_single_sensor(
    data, sensor_idx=SENSOR_IDX, train_ratio=0.7
)
temporal_feats = build_temporal_features(
    n_timestamps=data_norm.shape[0], interval_minutes=INTERVAL_MINUTES
)
X, y = create_windows(
    data_norm, temporal_feats,
    sensor_idx=SENSOR_IDX, T_in=T_IN, T_out=T_OUT
)
splits = temporal_split(X, y, train_ratio=0.7, val_ratio=0.1)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Entraînement CNN
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 5 — Entraînement CNN-1D")
model, history = train_cnn(
    splits,
    T_in=T_IN, T_out=T_OUT, n_channels=N_CHANNELS,
    epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR,
    dropout=DROPOUT, patience=PATIENCE,
    checkpoint_path=CHECKPOINT,
    scaler=scaler, sensor_idx=SENSOR_IDX, seed=SEED,
)

model.eval()

def predict_cnn(model, X_np):
    with torch.no_grad():
        t = torch.tensor(X_np, dtype=torch.float32)
        return model(t).cpu().numpy().flatten()

# ─────────────────────────────────────────────────────────────────────────────
# 6. Résidus CNN sur train et test
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 6 — Résidus CNN")

y_train_pred  = predict_cnn(model, splits["X_train"])
y_train_true  = splits["y_train"].flatten()
residus_train = y_train_true - y_train_pred

y_test_pred  = predict_cnn(model, splits["X_test"])
y_test_true  = splits["y_test"].flatten()
residus_test = y_test_true - y_test_pred

print(f"  Train — mean={residus_train.mean():.5f} | std={residus_train.std():.5f}")
print(f"  Test  — mean={residus_test.mean():.5f}  | std={residus_test.std():.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. ARIMA rolling forecast
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nÉTAPE 7 — ARIMA{ARIMA_ORDER} rolling forecast ({ROLLING_N_MAX} pts)")
print("  Principe : 1 fit ARIMA + forecast(1) par pas de temps")

n_rolling          = min(ROLLING_N_MAX, len(residus_test))
arima_corrections  = np.zeros(n_rolling)
history_arima      = list(residus_train)   # historique initial = train

for i in range(n_rolling):
    if i % 100 == 0:
        print(f"  Step {i:>4}/{n_rolling} ...", end="\r")

    try:
        fit        = ARIMA(history_arima, order=ARIMA_ORDER).fit(
                        method='innovations_mle')
        correction = float(fit.forecast(steps=1).iloc[0])
    except Exception:
        correction = 0.0

    arima_corrections[i] = correction
    history_arima.append(float(residus_test[i]))   # on révèle le vrai résidu

print(f"\n  ✅ Rolling terminé")
print(f"  Corrections — mean={arima_corrections.mean():.5f} | "
      f"std={arima_corrections.std():.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Prédictions hybrides sur la fenêtre rolling
# ─────────────────────────────────────────────────────────────────────────────
y_true_sub   = y_test_true[:n_rolling]
y_cnn_sub    = y_test_pred[:n_rolling]
y_hybrid_sub = y_cnn_sub + arima_corrections
y_base_sub   = splits["X_test"][:n_rolling, 0, -1]

# ─────────────────────────────────────────────────────────────────────────────
# 9. Métriques
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 9 — Métriques comparatives")

def denorm(y):
    return scaler.inverse_transform(
        np.array(y).reshape(-1, 1)
    ).ravel()

def metrics(yt, yp):
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae  = mean_absolute_error(yt, yp)
    r2   = 1 - np.sum((yt-yp)**2) / np.sum((yt-yt.mean())**2)
    mape = np.mean(np.abs((yt-yp)/(np.abs(yt)+1e-8))) * 100
    return rmse, mae, r2, mape

y_true_d   = denorm(y_true_sub)
y_cnn_d    = denorm(y_cnn_sub)
y_hybrid_d = denorm(y_hybrid_sub)
y_base_d   = denorm(y_base_sub)

print(f"\n  {'Modèle':<22} {'RMSE':>8} {'MAE':>8} {'R²':>7} {'MAPE':>9}")
print(f"  {'─'*58}")

results = {}
for label, yt, yp in [
    ("Baseline",    y_true_d, y_base_d),
    ("CNN-1D",      y_true_d, y_cnn_d),
    ("CNN + ARIMA", y_true_d, y_hybrid_d),
]:
    r = metrics(yt, yp)
    results[label] = r
    print(f"  {label:<22} {r[0]:>8.2f} {r[1]:>8.2f} {r[2]:>7.4f} {r[3]:>8.2f}%")

gain_rmse = (results["CNN-1D"][0] - results["CNN + ARIMA"][0]) / results["CNN-1D"][0] * 100
gain_mae  = (results["CNN-1D"][1] - results["CNN + ARIMA"][1]) / results["CNN-1D"][1] * 100
print(f"\n  Gain CNN+ARIMA vs CNN seul :")
print(f"  RMSE : {gain_rmse:+.2f}%  |  MAE : {gain_mae:+.2f}%")
print("  ✅ ARIMA améliore le CNN" if gain_rmse > 0
      else "  ⚠️  Résidus trop bruités pour ARIMA")

# ─────────────────────────────────────────────────────────────────────────────
# 10. Visualisations
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 10 — Visualisations")
N_SHOW = min(200, n_rolling)
zero_d = scaler.inverse_transform([[0]])[0, 0]   # valeur dénorm de 0

# ── Fig 1 ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

ax = axes[0]
ax.plot(y_true_d[:N_SHOW],   label="Réel",        color="blue",   lw=1.5)
ax.plot(y_cnn_d[:N_SHOW],    label="CNN-1D",      color="orange", lw=1.2, ls="--")
ax.plot(y_hybrid_d[:N_SHOW], label="CNN + ARIMA", color="purple", lw=1.2, ls="-.")
ax.set_title(f"Capteur {SENSOR_IDX} — Rolling ARIMA ({N_SHOW} pts)")
ax.set_ylabel("Débit (veh/h)"); ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1]
residu_veh   = y_true_d[:N_SHOW] - y_cnn_d[:N_SHOW]
correct_veh  = denorm(arima_corrections[:N_SHOW]) - zero_d
ax.plot(residu_veh,  label="Résidus CNN (veh/h)",  color="orange", lw=1)
ax.plot(correct_veh, label="Correction ARIMA rolling", color="purple", lw=1.2, ls="--")
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_title("Résidus CNN vs Correction ARIMA rolling (veh/h)")
ax.set_ylabel("Résidu (veh/h)"); ax.set_xlabel("Pas de temps")
ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/cnn_arima/predictions_comparison.png", dpi=150)
plt.close()
print("  → results/cnn_arima/predictions_comparison.png")

# ── Fig 2 : Scatter ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, yp, titre in zip(axes, [y_cnn_d, y_hybrid_d], ["CNN-1D", "CNN+ARIMA"]):
    ax.scatter(y_true_d, yp, alpha=0.3, s=5, color="steelblue")
    lim = [min(y_true_d.min(), yp.min()), max(y_true_d.max(), yp.max())]
    ax.plot(lim, lim, "r--", lw=1.5, label="Parfait y=x")
    ax.set_title(f"{titre}  (R²={metrics(y_true_d,yp)[2]:.4f})")
    ax.set_xlabel("Réel (veh/h)"); ax.set_ylabel("Prédit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle(f"Scatter — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig("results/cnn_arima/scatter_comparison.png", dpi=150)
plt.close()
print("  → results/cnn_arima/scatter_comparison.png")

# ── Fig 3 : Barplot ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
labels  = ["Baseline", "CNN-1D", "CNN+ARIMA"]
keys    = ["Baseline", "CNN-1D", "CNN + ARIMA"]
colors  = ["gray", "orange", "purple"]

for ax, idx, titre, ylabel in zip(
    axes, [0, 1],
    ["RMSE (veh/h) — plus bas = mieux", "MAE (veh/h) — plus bas = mieux"],
    ["RMSE", "MAE"]
):
    vals = [results[k][idx] for k in keys]
    ax.bar(labels, vals, color=colors)
    ax.set_title(titre); ax.set_ylabel(ylabel)
    for i, v in enumerate(vals):
        ax.text(i, v+1, f"{v:.1f}", ha="center", fontsize=10)

plt.suptitle(f"Comparaison — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig("results/cnn_arima/metrics_comparison.png", dpi=150)
plt.close()
print("  → results/cnn_arima/metrics_comparison.png")

print(f"\n✅ CNN+ARIMA rolling terminé — Capteur {SENSOR_IDX}")
print(f"   Résultats dans results/cnn_arima/")