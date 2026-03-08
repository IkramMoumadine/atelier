"""
main_arima.py
=============
Entraînement et évaluation ARIMA sur PEMS07.
Génère les mêmes graphes que CNN1D pour comparaison directe.

Usage :
    python main_arima.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

os.makedirs('results/arima', exist_ok=True)

# ─── Config ──────────────────────────────────────────────────────────────────
FILE_PATH   = "data/PEMS07/data.npy"
SENSOR_IDX  = 13
ORDER       = (12, 1, 6)       # ARIMA(p, d, q)
#CACHE_PATH = 'results/arima/predictions_cache.npy'
CACHE_PATH = f'results/arima/cache_capteur{SENSOR_IDX}_p{ORDER[0]}d{ORDER[1]}q{ORDER[2]}.npy'
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.10             # non utilisé pour ARIMA mais cohérent avec CNN

# ─── 1. Chargement ───────────────────────────────────────────────────────────
print("=" * 60)
print("ÉTAPE 1 — Chargement des données")
print("=" * 60)

raw = np.load(FILE_PATH)
if raw.ndim == 3:
    raw = raw[:, :, 0]

signal = raw[:, SENSOR_IDX].astype(np.float64)
print(f"Capteur {SENSOR_IDX} | {len(signal)} timesteps | "
      f"min={signal.min():.1f} | max={signal.max():.1f}")

# ─── 2. Normalisation MinMax ─────────────────────────────────────────────────
print("\nÉTAPE 2 — Normalisation MinMax")

n_total = len(signal)
n_train = int(TRAIN_RATIO * n_total)
n_val   = int(VAL_RATIO * n_total)
n_test  = n_total - n_train - n_val

scaler = MinMaxScaler()
train_raw = signal[:n_train].reshape(-1, 1)
scaler.fit(train_raw)

signal_norm = scaler.transform(signal.reshape(-1, 1)).flatten()

train_signal = signal_norm[:n_train]
test_signal  = signal_norm[n_train + n_val:]

print(f"  Train : {n_train} | Val : {n_val} | Test : {n_test}")

# ─── 3. Entraînement ARIMA ───────────────────────────────────────────────────
print(f"\nÉTAPE 3 — Entraînement ARIMA{ORDER}")
print("  (peut prendre quelques minutes sur CPU...)")

model = ARIMA(train_signal, order=ORDER)
fit   = model.fit()
print(f"  AIC = {fit.aic:.2f} | BIC = {fit.bic:.2f}")

# ─── 4. Prédiction glissante (avec cache) ────────────────────────────────────
print("\nÉTAPE 4 — Prédiction glissante sur TEST")

y_true_norm = test_signal

if os.path.exists(CACHE_PATH):
    print("  Cache trouvé → chargement direct (pas de réentraînement)")
    y_pred_norm = np.load(CACHE_PATH)
    print(f"  {len(y_pred_norm)} prédictions chargées depuis {CACHE_PATH}")
else:
    print("  Pas de cache — rolling forecast (peut prendre ~5 minutes)...")
    HISTORY_WINDOW = 500
    history     = list(train_signal[-HISTORY_WINDOW:])
    y_pred_norm = []

    for i, true_val in enumerate(y_true_norm):
        if i % 200 == 0:
            print(f"  {i}/{len(y_true_norm)}...")
        model_i = ARIMA(history, order=ORDER)
        fit_i   = model_i.fit()
        pred    = fit_i.forecast(steps=1)[0]
        y_pred_norm.append(float(pred))
        history.append(float(true_val))
        if len(history) > HISTORY_WINDOW:
            history.pop(0)

    y_pred_norm = np.array(y_pred_norm)
    np.save(CACHE_PATH, y_pred_norm)
    print(f"  Cache sauvegardé → {CACHE_PATH}")

# Dénormalisation
y_true = scaler.inverse_transform(y_true_norm.reshape(-1, 1)).flatten()
y_pred = scaler.inverse_transform(y_pred_norm.reshape(-1, 1)).flatten()

# ─── 5. Métriques ────────────────────────────────────────────────────────────
print("\nÉTAPE 5 — Métriques")

# Baseline persistance : f(t+1) = f(t)
baseline_pred = y_true_norm[:-1]
baseline_true = y_true_norm[1:]

rmse_bl = np.sqrt(mean_squared_error(baseline_true, baseline_pred))
mae_bl  = mean_absolute_error(baseline_true, baseline_pred)

rmse = np.sqrt(mean_squared_error(y_true_norm, y_pred_norm))
mae  = mean_absolute_error(y_true_norm, y_pred_norm)
mse  = mean_squared_error(y_true_norm, y_pred_norm)

# MAPE (filtre valeurs proches de 0)
mask = y_true > 1.0
if mask.sum() > 0:
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
else:
    mape = float('nan')

gain_rmse = (rmse_bl - rmse) / rmse_bl * 100
gain_mae  = (mae_bl  - mae)  / mae_bl  * 100

print(f"\n  {'Métrique':<12} {'Baseline':>12} {'ARIMA':>12} {'Gain':>10}")
print(f"  {'─'*50}")
print(f"  {'RMSE':<12} {rmse_bl:>12.6f} {rmse:>12.6f} {gain_rmse:>+9.1f}%")
print(f"  {'MAE':<12} {mae_bl:>12.6f} {mae:>12.6f} {gain_mae:>+9.1f}%")
print(f"  {'MSE':<12} {'':>12} {mse:>12.6f}")
print(f"  {'MAPE':<12} {'':>12} {mape:>11.2f}%")

print(f"\n  Valeurs dénormalisées :")
rmse_d = np.sqrt(mean_squared_error(y_true, y_pred))
mae_d  = mean_absolute_error(y_true, y_pred)
print(f"  RMSE = {rmse_d:.3f} veh/h | MAE = {mae_d:.3f} veh/h")

# ─── 6. Visualisation — Prédictions ──────────────────────────────────────────
print("\nÉTAPE 6 — Visualisations")

# Fenêtre : 2 jours complets centrés au milieu du test set
window = min(576, len(y_true))
start  = max(0, len(y_true) // 2 - window // 2)
yt = y_true[start:start + window]
yp = y_pred[start:start + window]

fig = plt.figure(figsize=(12, 7))
gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.4)

ax1 = fig.add_subplot(gs[0])
ax1.plot(yt, label='Réel',   color='#2196F3', linewidth=1.2)
ax1.plot(yp, label='Prédit', color='#FF5722', linewidth=1.2,
         linestyle='--', alpha=0.85)
ax1.set_ylabel('Débit (veh/h)')
ax1.set_title(
    f'ARIMA{ORDER} — Capteur {SENSOR_IDX} | '
    f'RMSE={rmse_d:.4f} | MAE={mae_d:.4f} '
    f'(fenêtre t={start}:{start+window})',
    fontweight='bold'
)
ax1.legend()
ax1.grid(True, alpha=0.3)

residus = yt - yp
ax2 = fig.add_subplot(gs[1])
colors = ['#4CAF50' if r >= 0 else '#F44336' for r in residus]
ax2.bar(range(len(residus)), residus, color=colors, alpha=0.7, width=1.0)
ax2.axhline(0, color='black', linewidth=0.8)
ax2.set_xlabel('Échantillons')
ax2.set_ylabel('Résidu (réel − prédit)')
ax2.set_title('Résidus (réel − prédit)')
ax2.grid(True, alpha=0.3, axis='y')

plt.suptitle('ARIMA — Analyse des prédictions', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('results/arima/predictions.png', dpi=150, bbox_inches='tight')
print("  Figure sauvegardée → results/arima/predictions.png")
plt.close()

# ─── 7. Visualisation — Évolution 3 jours ────────────────────────────────────
steps_per_day = 288
fig, ax = plt.subplots(figsize=(14, 4))
colors_days = ['#2196F3', '#FF5722', '#4CAF50']
for d in range(3):
    s = d * steps_per_day
    e = (d + 1) * steps_per_day
    x = np.linspace(0, 24, steps_per_day)
    seg = signal[s:e]
    ax.plot(x, seg, color=colors_days[d], label=f'Jour {d+1}', linewidth=1.2)
ax.set_title(f'Capteur {SENSOR_IDX} — évolution sur 3 jours', fontsize=12)
ax.set_xlabel('Heure de la journée')
ax.set_ylabel('Débit (veh/h)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/arima/signal_3jours.png', dpi=150, bbox_inches='tight')
print("  Figure sauvegardée → results/arima/signal_3jours.png")
plt.close()

# ─── 8. Visualisation — Analyse résidus ARIMA ───────────────────────────────
from statsmodels.graphics.tsaplots import plot_acf

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Distribution des résidus d'entraînement
train_resid = fit.resid
axes[0].hist(train_resid, bins=50, color='#2196F3', alpha=0.7, edgecolor='white')
axes[0].axvline(train_resid.mean(), color='red', linestyle='--', linewidth=1.5,
                label=f'Moyenne={train_resid.mean():.4f}')
axes[0].set_title('Distribution des résidus (train)')
axes[0].set_xlabel('Résidu')
axes[0].set_ylabel('Fréquence')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# ACF des résidus
plot_acf(train_resid, lags=40, ax=axes[1], color='#2196F3', alpha=0.05)
axes[1].set_title('ACF des résidus — vérification stationnarité')
axes[1].grid(True, alpha=0.3)

plt.suptitle(f'ARIMA{ORDER} — Diagnostic des résidus', fontsize=12,
             fontweight='bold')
plt.tight_layout()
plt.savefig('results/arima/residus_diagnostic.png', dpi=150, bbox_inches='tight')
print("  Figure sauvegardée → results/arima/residus_diagnostic.png")
plt.close()

print("\nARIMA terminé.")
print(f"  AIC={fit.aic:.2f} | RMSE={rmse:.4f} | MAE={mae:.4f} | MAPE={mape:.1f}%")