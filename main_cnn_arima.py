"""
main_cnn_arima.py
=================
Pipeline hybride CNN-1D + ARIMA rolling forecast sur résidus.

OPTIMISATION : les prédictions sont sauvegardées dans
  results/cnn_arima/predictions_cache.npz
Si ce fichier existe, le rolling ARIMA (92 min) est sauté
et on passe directement aux métriques et graphiques.

Graphiques générés (12 au total) :
  01_learning_curve.png        Courbe apprentissage CNN
  02_predictions_zoom.png      Prédictions 200 pts
  03_residuals_correction.png  Résidus vs correction ARIMA
  04_scatter.png               Scatter réel vs prédit
  05_residuals_distribution.png Histogramme résidus
  06_residuals_time.png        Résidus dans le temps
  07_mae_by_hour.png           MAE par heure de journée
  08_acf_residuals.png         Autocorrélation des résidus
  09_qq_plot.png               Q-Q plot normalité
  10_confusion_matrix.png      Matrice confusion 4 classes
  11_metrics_barplot.png       Barplot RMSE/MAE/R²
  12_classification_report.png Barplot F1 par classe
"""

import os, warnings, time
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics             import (mean_squared_error, mean_absolute_error,
                                         confusion_matrix, classification_report)
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf
import scipy.stats as stats

warnings.filterwarnings("ignore")
OUT = "results/cnn_arima"
os.makedirs(OUT, exist_ok=True)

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
CHECKPOINT       = f"{OUT}/best_cnn_model.pt"
SEED             = 42
ARIMA_ORDER      = (6, 0, 3)
REFIT_EVERY      = 12
CACHE_FILE       = f"{OUT}/predictions_cache.npz"

# Seuils trafic (veh/h) pour classification
THRESHOLDS = [330, 761, 942]
CLASS_NAMES = ["Faible", "Normal", "Dense", "Saturé"]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def denorm(y, scaler):
    return scaler.inverse_transform(np.array(y).reshape(-1,1)).ravel()

def compute_metrics(yt, yp):
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae  = mean_absolute_error(yt, yp)
    r2   = 1 - np.sum((yt-yp)**2) / np.sum((yt-yt.mean())**2)
    mape = np.mean(np.abs((yt-yp)/(np.abs(yt)+1e-8))) * 100
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}

def classify_traffic(values, thresholds):
    """Convertit des valeurs veh/h en classes 0-3."""
    classes = np.zeros(len(values), dtype=int)
    for i, t in enumerate(thresholds):
        classes[values > t] = i + 1
    return classes

def predict_cnn(model, X_np):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X_np, dtype=torch.float32)).cpu().numpy().flatten()

# ─────────────────────────────────────────────────────────────────────────────
# 1-4. Données → split
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("ÉTAPES 1-4 — Données, normalisation, fenêtres, split")
print("=" * 60)

data       = load_pems07(FILE_PATH)
sensor_raw = data[:, SENSOR_IDX]
print(f"Capteur {SENSOR_IDX} — min={sensor_raw.min():.1f} | "
      f"max={sensor_raw.max():.1f} | mean={sensor_raw.mean():.1f} veh/h")

data_norm, scaler = normalize_single_sensor(
    data, sensor_idx=SENSOR_IDX, train_ratio=0.7)
temporal_feats = build_temporal_features(
    n_timestamps=data_norm.shape[0], interval_minutes=INTERVAL_MINUTES)
X, y = create_windows(
    data_norm, temporal_feats,
    sensor_idx=SENSOR_IDX, T_in=T_IN, T_out=T_OUT)
splits = temporal_split(X, y, train_ratio=0.7, val_ratio=0.1)

# ─────────────────────────────────────────────────────────────────────────────
# 5. CNN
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

# ─────────────────────────────────────────────────────────────────────────────
# 6. Résidus CNN
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 6 — Résidus CNN")
residus_train = splits["y_train"].flatten() - predict_cnn(model, splits["X_train"])
y_test_pred   = predict_cnn(model, splits["X_test"])
y_test_true   = splits["y_test"].flatten()
residus_test  = y_test_true - y_test_pred
n_test        = len(y_test_true)

print(f"  Train — mean={residus_train.mean():.5f} | std={residus_train.std():.5f}")
print(f"  Test  — mean={residus_test.mean():.5f}  | std={residus_test.std():.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. ARIMA rolling — avec cache pour éviter de relancer 92 min
# ─────────────────────────────────────────────────────────────────────────────
if os.path.exists(CACHE_FILE):
    print(f"\nÉTAPE 7 — Cache trouvé → chargement depuis {CACHE_FILE}")
    cache             = np.load(CACHE_FILE)
    arima_corrections = cache["arima_corrections"]
    print(f"  Corrections chargées — mean={arima_corrections.mean():.5f} | "
          f"std={arima_corrections.std():.5f}")
else:
    n_fits = n_test // REFIT_EVERY + 1
    print(f"\nÉTAPE 7 — ARIMA{ARIMA_ORDER} rolling ({n_test} pts, "
          f"refit//{REFIT_EVERY} → {n_fits} fits)")

    t0                = time.time()
    arima_corrections = np.zeros(n_test)
    history_arima     = list(residus_train.astype(np.float64))
    i = 0; fit_count = 0

    while i < n_test:
        horizon = min(REFIT_EVERY, n_test - i)
        try:
            arr       = np.array(history_arima, dtype=np.float64)
            fit       = ARIMA(arr, order=ARIMA_ORDER).fit(method='innovations_mle')
            raw       = fit.forecast(steps=horizon)
            forecasts = np.asarray(raw, dtype=np.float64).flatten()
            if len(forecasts) < horizon:
                forecasts = np.pad(forecasts, (0, horizon - len(forecasts)))
        except Exception:
            forecasts = np.zeros(horizon)

        for j in range(horizon):
            arima_corrections[i+j] = float(forecasts[j])
            history_arima.append(float(residus_test[i+j]))

        fit_count += 1; i += horizon
        elapsed = time.time() - t0
        eta     = (elapsed/fit_count) * max(0, n_fits - fit_count)
        print(f"  Fit {fit_count:>4}/{n_fits} | pas {i:>5}/{n_test} | "
              f"{elapsed:.0f}s | ETA ~{eta:.0f}s", end="\r")

    elapsed_total = time.time() - t0
    print(f"\n  ✅ Rolling terminé en {elapsed_total:.1f}s")

    # Sauvegarde du cache
    np.savez(CACHE_FILE,
             arima_corrections=arima_corrections,
             y_test_true=y_test_true,
             y_test_pred=y_test_pred)
    print(f"  💾 Cache sauvegardé → {CACHE_FILE}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Prédictions finales
# ─────────────────────────────────────────────────────────────────────────────
y_hybrid = y_test_pred + arima_corrections
y_base   = splits["X_test"][:, 0, -1]

# Dénormalisation
y_true_d    = denorm(y_test_true, scaler)
y_cnn_d     = denorm(y_test_pred, scaler)
y_hybrid_d  = denorm(y_hybrid,    scaler)
y_base_d    = denorm(y_base,      scaler)
residus_d   = y_true_d - y_cnn_d
hybrid_res_d= y_true_d - y_hybrid_d

# ─────────────────────────────────────────────────────────────────────────────
# 9. Métriques
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 9 — Métriques")
m_base   = compute_metrics(y_true_d, y_base_d)
m_cnn    = compute_metrics(y_true_d, y_cnn_d)
m_hybrid = compute_metrics(y_true_d, y_hybrid_d)

print(f"\n  {'Modèle':<22} {'RMSE':>8} {'MAE':>8} {'R²':>7} {'MAPE':>9}")
print(f"  {'─'*58}")
for label, m in [("Baseline", m_base), ("CNN-1D", m_cnn), ("CNN+ARIMA", m_hybrid)]:
    print(f"  {label:<22} {m['rmse']:>8.2f} {m['mae']:>8.2f} "
          f"{m['r2']:>7.4f} {m['mape']:>8.2f}%")

gain_rmse = (m_cnn['rmse'] - m_hybrid['rmse']) / m_cnn['rmse'] * 100
gain_mae  = (m_cnn['mae']  - m_hybrid['mae'])  / m_cnn['mae']  * 100
print(f"\n  Gain CNN+ARIMA : RMSE={gain_rmse:+.2f}% | MAE={gain_mae:+.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 10. Timestamps pour MAE par heure
# ─────────────────────────────────────────────────────────────────────────────
# Les fenêtres commencent à l'indice T_IN, le test commence après train+val
n_train_val = len(splits["X_train"]) + len(splits["X_val"])
test_start_idx = T_IN + n_train_val   # indice dans data_norm
steps_per_day  = 24 * 60 // INTERVAL_MINUTES  # 288

test_hours = np.array([
    ((test_start_idx + i) % steps_per_day) * INTERVAL_MINUTES // 60
    for i in range(n_test)
])

# ─────────────────────────────────────────────────────────────────────────────
# 11. Graphiques
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 10 — Génération des 12 graphiques")
N_SHOW   = 200
zero_d   = scaler.inverse_transform([[0]])[0, 0]
COLORS   = {"base": "gray", "cnn": "orange", "hybrid": "purple", "real": "blue"}

# ── 01 Courbe d'apprentissage ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
train_losses = history.get("train_loss", [])
val_losses   = history.get("val_loss",   [])
if train_losses:
    ax.plot(train_losses, label="Train loss", color="blue")
    ax.plot(val_losses,   label="Val loss",   color="orange")
    best_ep = int(np.argmin(val_losses))
    ax.axvline(best_ep, color="red", ls="--", label=f"Best epoch {best_ep+1}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (MAE normalisée)")
    ax.set_title("Courbe d'apprentissage CNN-1D")
    ax.legend(); ax.grid(True, alpha=0.3)
else:
    ax.text(0.5, 0.5, "Historique non disponible", ha="center", va="center",
            transform=ax.transAxes, fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT}/01_learning_curve.png", dpi=150); plt.close()
print("  ✅ 01_learning_curve.png")

# ── 02 Prédictions zoom 200 pts ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(y_true_d[:N_SHOW],   label="Réel",        color=COLORS["real"],   lw=1.5)
ax.plot(y_cnn_d[:N_SHOW],    label="CNN-1D",      color=COLORS["cnn"],    lw=1.2, ls="--")
ax.plot(y_hybrid_d[:N_SHOW], label="CNN+ARIMA",   color=COLORS["hybrid"], lw=1.2, ls="-.")
ax.set_title(f"Capteur {SENSOR_IDX} — Prédictions ({N_SHOW} premiers points du test)")
ax.set_xlabel("Pas de temps (×5min)"); ax.set_ylabel("Débit (veh/h)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/02_predictions_zoom.png", dpi=150); plt.close()
print("  ✅ 02_predictions_zoom.png")

# ── 03 Résidus vs correction ARIMA ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
correct_veh = denorm(arima_corrections[:N_SHOW], scaler) - zero_d
ax.plot(residus_d[:N_SHOW],  label="Résidus CNN (veh/h)",       color=COLORS["cnn"],    lw=1)
ax.plot(correct_veh,          label="Correction ARIMA rolling",  color=COLORS["hybrid"], lw=1.2, ls="--")
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_title("Résidus CNN vs Correction ARIMA rolling")
ax.set_xlabel("Pas de temps"); ax.set_ylabel("veh/h")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/03_residuals_correction.png", dpi=150); plt.close()
print("  ✅ 03_residuals_correction.png")

# ── 04 Scatter réel vs prédit ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, yp, titre, m in zip(
    axes,
    [y_cnn_d, y_hybrid_d],
    ["CNN-1D", "CNN+ARIMA"],
    [m_cnn, m_hybrid]
):
    ax.scatter(y_true_d, yp, alpha=0.2, s=3, color="steelblue")
    lim = [min(y_true_d.min(), yp.min()), max(y_true_d.max(), yp.max())]
    ax.plot(lim, lim, "r--", lw=1.5, label="Parfait y=x")
    ax.set_title(f"{titre}  R²={m['r2']:.4f}")
    ax.set_xlabel("Réel (veh/h)"); ax.set_ylabel("Prédit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle(f"Scatter réel vs prédit — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/04_scatter.png", dpi=150); plt.close()
print("  ✅ 04_scatter.png")

# ── 05 Distribution des résidus ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, res, titre in zip(
    axes,
    [residus_d, hybrid_res_d],
    ["Résidus CNN-1D", "Résidus CNN+ARIMA"]
):
    ax.hist(res, bins=60, color="steelblue", alpha=0.7, density=True, label="Distribution")
    mu, sigma = res.mean(), res.std()
    x = np.linspace(res.min(), res.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), "r-", lw=2, label=f"Gaussienne\nμ={mu:.1f}, σ={sigma:.1f}")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set_title(titre); ax.set_xlabel("Résidu (veh/h)"); ax.set_ylabel("Densité")
    ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle("Distribution des résidus", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/05_residuals_distribution.png", dpi=150); plt.close()
print("  ✅ 05_residuals_distribution.png")

# ── 06 Résidus dans le temps ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
axes[0].plot(residus_d[:500],   color=COLORS["cnn"],    lw=0.8, alpha=0.8)
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].set_title("Résidus CNN-1D dans le temps (500 pts)"); axes[0].set_ylabel("veh/h")
axes[0].grid(True, alpha=0.3)

axes[1].plot(hybrid_res_d[:500], color=COLORS["hybrid"], lw=0.8, alpha=0.8)
axes[1].axhline(0, color="black", lw=0.8, ls="--")
axes[1].set_title("Résidus CNN+ARIMA dans le temps (500 pts)")
axes[1].set_xlabel("Pas de temps"); axes[1].set_ylabel("veh/h")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/06_residuals_time.png", dpi=150); plt.close()
print("  ✅ 06_residuals_time.png")

# ── 07 MAE par heure ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, yp, titre in zip(
    axes,
    [y_cnn_d, y_hybrid_d],
    ["CNN-1D", "CNN+ARIMA"]
):
    mae_by_hour = np.zeros(24)
    for h in range(24):
        mask = test_hours == h
        if mask.sum() > 0:
            mae_by_hour[h] = mean_absolute_error(y_true_d[mask], yp[mask])
    bars = ax.bar(range(24), mae_by_hour,
                  color=[COLORS["cnn"] if titre=="CNN-1D" else COLORS["hybrid"]]*24,
                  alpha=0.8)
    ax.set_title(f"MAE par heure — {titre}")
    ax.set_xlabel("Heure de la journée"); ax.set_ylabel("MAE (veh/h)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h}h" for h in range(0, 24, 2)])
    ax.grid(True, axis="y", alpha=0.3)
    # Heure de pointe
    worst_h = int(np.argmax(mae_by_hour))
    ax.axvline(worst_h, color="red", ls="--", lw=1.5,
               label=f"Pire : {worst_h}h ({mae_by_hour[worst_h]:.0f})")
    ax.legend()
plt.suptitle(f"MAE par heure de la journée — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/07_mae_by_hour.png", dpi=150); plt.close()
print("  ✅ 07_mae_by_hour.png")

# ── 08 ACF des résidus ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(residus_d[:2000],    ax=axes[0], lags=48, alpha=0.05,
         title="ACF Résidus CNN-1D (lags=48, soit 4h)")
plot_acf(hybrid_res_d[:2000], ax=axes[1], lags=48, alpha=0.05,
         title="ACF Résidus CNN+ARIMA (lags=48, soit 4h)")
for ax in axes:
    ax.set_xlabel("Lag (×5min)"); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/08_acf_residuals.png", dpi=150); plt.close()
print("  ✅ 08_acf_residuals.png")

# ── 09 Q-Q plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, res, titre in zip(
    axes,
    [residus_d, hybrid_res_d],
    ["CNN-1D", "CNN+ARIMA"]
):
    (osm, osr), (slope, intercept, r) = stats.probplot(res, dist="norm")
    ax.plot(osm, osr, "o", color="steelblue", ms=2, alpha=0.5, label="Données")
    ax.plot(osm, slope*np.array(osm)+intercept, "r-", lw=2, label=f"Théorique (r={r:.3f})")
    ax.set_title(f"Q-Q Plot — Résidus {titre}")
    ax.set_xlabel("Quantiles théoriques"); ax.set_ylabel("Quantiles observés")
    ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle("Normalité des résidus", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/09_qq_plot.png", dpi=150); plt.close()
print("  ✅ 09_qq_plot.png")

# ── 10 Matrice de confusion ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, yp, titre in zip(
    axes,
    [y_cnn_d, y_hybrid_d],
    ["CNN-1D", "CNN+ARIMA"]
):
    y_true_cls = classify_traffic(y_true_d, THRESHOLDS)
    y_pred_cls = classify_traffic(yp,       THRESHOLDS)
    cm = confusion_matrix(y_true_cls, y_pred_cls)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, rotation=30)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    ax.set_title(f"Matrice de confusion — {titre}")

    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center",
                    color="white" if cm_norm[i,j] > 0.5 else "black",
                    fontsize=8)
    plt.colorbar(im, ax=ax)

plt.suptitle(f"Matrices de confusion — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/10_confusion_matrix.png", dpi=150); plt.close()
print("  ✅ 10_confusion_matrix.png")

# ── 11 Barplot métriques RMSE / MAE / R² ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
labels  = ["Baseline", "CNN-1D", "CNN+ARIMA"]
metrics_list = [m_base, m_cnn, m_hybrid]
colors  = [COLORS["base"], COLORS["cnn"], COLORS["hybrid"]]

for ax, key, titre, ylabel in zip(
    axes,
    ["rmse", "mae", "r2"],
    ["RMSE (veh/h) ↓", "MAE (veh/h) ↓", "R² ↑"],
    ["RMSE", "MAE", "R²"]
):
    vals = [m[key] for m in metrics_list]
    bars = ax.bar(labels, vals, color=colors)
    ax.set_title(titre); ax.set_ylabel(ylabel)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.005 if key=="r2" else 1),
                f"{v:.4f}" if key=="r2" else f"{v:.1f}",
                ha="center", fontsize=10, fontweight="bold")
    if key == "r2":
        ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)

plt.suptitle(f"Comparaison des métriques — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/11_metrics_barplot.png", dpi=150); plt.close()
print("  ✅ 11_metrics_barplot.png")

# ── 12 F1 par classe ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, yp, titre in zip(
    axes,
    [y_cnn_d, y_hybrid_d],
    ["CNN-1D", "CNN+ARIMA"]
):
    y_true_cls = classify_traffic(y_true_d, THRESHOLDS)
    y_pred_cls = classify_traffic(yp,       THRESHOLDS)
    report     = classification_report(y_true_cls, y_pred_cls,
                                        target_names=CLASS_NAMES,
                                        output_dict=True)
    f1_scores  = [report[c]["f1-score"] for c in CLASS_NAMES]
    acc        = report["accuracy"]

    bar_colors = [COLORS["cnn"] if titre=="CNN-1D" else COLORS["hybrid"]] * 4
    bars = ax.bar(CLASS_NAMES, f1_scores, color=bar_colors, alpha=0.8)
    ax.axhline(acc, color="red", ls="--", lw=1.5,
               label=f"Accuracy globale : {acc:.3f}")
    ax.set_title(f"F1-score par classe — {titre}")
    ax.set_ylabel("F1-score"); ax.set_ylim(0, 1.05)
    for bar, v in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", fontsize=10)
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)

plt.suptitle(f"F1-score par classe trafic — Capteur {SENSOR_IDX}", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/12_classification_report.png", dpi=150); plt.close()
print("  ✅ 12_classification_report.png")

# ─────────────────────────────────────────────────────────────────────────────
# Résumé final
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"RÉSUMÉ FINAL — Capteur {SENSOR_IDX}")
print(f"{'='*60}")
print(f"  {'Modèle':<22} {'RMSE':>8} {'MAE':>8} {'R²':>7} {'MAPE':>9}")
print(f"  {'─'*58}")
for label, m in [("Baseline", m_base), ("CNN-1D", m_cnn), ("CNN+ARIMA", m_hybrid)]:
    print(f"  {label:<22} {m['rmse']:>8.2f} {m['mae']:>8.2f} "
          f"{m['r2']:>7.4f} {m['mape']:>8.2f}%")
print(f"\n  Gain CNN+ARIMA vs CNN : RMSE={gain_rmse:+.2f}% | MAE={gain_mae:+.2f}%")
print(f"\n  12 graphiques sauvegardés dans {OUT}/")
print(f"  Cache ARIMA sauvegardé → {CACHE_FILE}")
print(f"  (Prochain lancement : rolling ignoré, graphiques régénérés en <1min)")