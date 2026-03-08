"""
visualization.py
================
Fonctions de visualisation pour le CNN 1D.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ─────────────────────────────────────────────────────────────────────────────
# 1. Signal brut d'un capteur sur 3 jours
# ─────────────────────────────────────────────────────────────────────────────

def plot_sensor_3days(data: np.ndarray, sensor_idx: int = 0,
                      interval: int = 5, save_path: str = None):
    """
    Affiche la vitesse d'un capteur sur 3 jours consécutifs.

    Paramètres
    ----------
    data       : np.ndarray, shape (T, N)
    sensor_idx : index du capteur
    interval   : intervalle en minutes entre mesures (5 min PEMS07)
    save_path  : str ou None — chemin pour sauvegarder la figure
    """
    timestamps_per_day = int(24 * 60 / interval)
    if data.shape[0] < 3 * timestamps_per_day:
        print("⚠ Pas assez de données pour 3 jours complets.")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    colors  = ["#2196F3", "#FF5722", "#4CAF50"]

    for day in range(3):
        start = day * timestamps_per_day
        end   = (day + 1) * timestamps_per_day
        x     = np.linspace(0, 24, timestamps_per_day)
        ax.plot(x, data[start:end, sensor_idx],
                color=colors[day], label=f"Jour {day + 1}", linewidth=1.2)

    ax.set_xlabel("Heure de la journée")
    ax.set_ylabel("Vitesse")
    ax.set_title(f"Capteur {sensor_idx} — évolution sur 3 jours")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Courbes de loss (train / validation)
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss_curves(history: dict, save_path: str = None):
    """
    Trace les courbes de loss train et validation au fil des epochs.

    Paramètres
    ----------
    history   : dict avec clés 'train_loss' et 'val_loss'
    save_path : str ou None
    """
    epochs     = range(1, len(history["train_loss"]) + 1)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    best_val   = min(history["val_loss"])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["train_loss"], label="Train loss",
            color="#2196F3", linewidth=1.5)
    ax.plot(epochs, history["val_loss"],   label="Val loss",
            color="#FF5722", linewidth=1.5, linestyle="--")
    ax.axvline(best_epoch, color="green", linestyle=":", linewidth=1,
               label=f"Meilleur epoch ({best_epoch})")
    ax.scatter([best_epoch], [best_val], color="green", zorder=5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MAE)")
    ax.set_title("CNN1D — Courbes d'apprentissage", fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Prédictions vs valeurs réelles
# ─────────────────────────────────────────────────────────────────────────────

def plot_predictions(model: torch.nn.Module, X: np.ndarray,
                     y: np.ndarray, sensor_idx: int = 0,
                     n_samples: int = 200, scaler=None,
                     save_path: str = None):
    """
    Trace les prédictions du modèle vs les valeurs réelles.
    Zoom automatique sur la fenêtre la plus variable.

    Paramètres
    ----------
    model      : CNN1D entraîné
    X, y       : données numpy
    sensor_idx : index du capteur
    n_samples  : nombre d'échantillons à afficher
    scaler     : MinMaxScaler (optionnel, pour afficher en unité réelle)
    save_path  : str ou None
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    X_tensor = torch.tensor(X[:n_samples], dtype=torch.float32).to(device)
    with torch.no_grad():
        y_pred = model(X_tensor).cpu().numpy().flatten()

    y_true = y[:n_samples].flatten()

    if scaler is not None:
        from src.data.preprocessing import denormalize
        y_pred = denormalize(y_pred, scaler, sensor_idx)
        y_true = denormalize(y_true, scaler, sensor_idx)
        ylabel = "Vitesse (unité réelle)"
    else:
        ylabel = "Vitesse normalisée"

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)

    # 2 jours complets centrés au milieu du test set
    # 288 pas = 1 jour × 2 = 576 pas affichés
    window_size = min(576, len(y_true))
    best_start  = max(0, len(y_true) // 2 - window_size // 2)

    y_show_true = y_true[best_start:best_start + window_size]
    y_show_pred = y_pred[best_start:best_start + window_size]

    fig = plt.figure(figsize=(12, 7))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.4)

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(y_show_true, label="Réel",   color="#2196F3", linewidth=1.2)
    ax1.plot(y_show_pred, label="Prédit", color="#FF5722",
             linewidth=1.2, linestyle="--", alpha=0.85)
    ax1.set_ylabel(ylabel)
    ax1.set_title(f"CNN1D — Capteur {sensor_idx} | RMSE={rmse:.4f} | MAE={mae:.4f} "
                  f"(fenêtre t={best_start}:{best_start+window_size})",
                  fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1])
    residuals = y_show_true - y_show_pred
    ax2.bar(range(len(residuals)), residuals,
            color=["#E53935" if r < 0 else "#43A047" for r in residuals],
            width=1.0, alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Échantillons")
    ax2.set_ylabel("Résidu")
    ax2.set_title("Résidus (réel − prédit)")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("CNN1D — Analyse des prédictions", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Comparaison erreurs CNN vs Baseline
# ─────────────────────────────────────────────────────────────────────────────

def plot_error_comparison(y_true: np.ndarray, y_pred: np.ndarray,
                           y_baseline: np.ndarray, sensor_idx: int = 0,
                           scaler=None, save_path: str = None):
    """
    4 panneaux comparatifs CNN vs Baseline :
      1. Barres MAE / RMSE / MSE / MAPE
      2. Distribution des erreurs absolues
      3. Erreurs absolues dans le temps
      4. Scatter réel vs prédit
    """
    if scaler is not None:
        from src.data.preprocessing import denormalize
        y_true     = denormalize(y_true.flatten(),     scaler, sensor_idx)
        y_pred     = denormalize(y_pred.flatten(),     scaler, sensor_idx)
        y_baseline = denormalize(y_baseline.flatten(), scaler, sensor_idx)
        unit = "(dénormalisé)"
    else:
        y_true     = y_true.flatten()
        y_pred     = y_pred.flatten()
        y_baseline = y_baseline.flatten()
        unit = "(normalisé)"

    epsilon = 1e-8
    metrics = {
        "MAE" : (mean_absolute_error(y_true, y_baseline),
                 mean_absolute_error(y_true, y_pred)),
        "RMSE": (np.sqrt(mean_squared_error(y_true, y_baseline)),
                 np.sqrt(mean_squared_error(y_true, y_pred))),
        "MSE" : (mean_squared_error(y_true, y_baseline),
                 mean_squared_error(y_true, y_pred)),
        "MAPE": (np.mean(np.abs((y_true - y_baseline) / (np.abs(y_true) + epsilon))) * 100,
                 np.mean(np.abs((y_true - y_pred)     / (np.abs(y_true) + epsilon))) * 100),
    }

    err_cnn      = np.abs(y_true - y_pred)
    err_baseline = np.abs(y_true - y_baseline)

    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)
    colors = {"Baseline": "#E53935", "CNN 1D": "#1E88E5"}

    # Panneau 1 — barres comparatives
    ax1 = fig.add_subplot(gs[0, 0])
    x   = np.arange(len(metrics))
    w   = 0.35
    vals_base = [v[0] for v in metrics.values()]
    vals_cnn  = [v[1] for v in metrics.values()]
    ax1.bar(x - w/2, vals_base, w, label="Baseline",
            color=colors["Baseline"], alpha=0.85)
    ax1.bar(x + w/2, vals_cnn,  w, label="CNN 1D",
            color=colors["CNN 1D"],   alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics.keys())
    ax1.set_title(f"Comparaison des métriques {unit}")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    for i, (vb, vc) in enumerate(zip(vals_base, vals_cnn)):
        gain = (vb - vc) / vb * 100
        ax1.text(i, max(vb, vc) * 1.02, f"+{gain:.1f}%",
                 ha='center', fontsize=9, color='green', fontweight='bold')

    # Panneau 2 — distribution des erreurs
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(err_baseline, bins=40, alpha=0.6, label="Baseline",
             color=colors["Baseline"], density=True)
    ax2.hist(err_cnn,      bins=40, alpha=0.6, label="CNN 1D",
             color=colors["CNN 1D"],   density=True)
    ax2.axvline(err_baseline.mean(), color=colors["Baseline"],
                linestyle='--', linewidth=1.5,
                label=f"Moy. Baseline={err_baseline.mean():.3f}")
    ax2.axvline(err_cnn.mean(),      color=colors["CNN 1D"],
                linestyle='--', linewidth=1.5,
                label=f"Moy. CNN={err_cnn.mean():.3f}")
    ax2.set_title("Distribution des erreurs absolues")
    ax2.set_xlabel("Erreur absolue")
    ax2.set_ylabel("Densité")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Panneau 3 — erreurs dans le temps
    ax3 = fig.add_subplot(gs[1, 0])
    t   = np.arange(len(err_cnn))
    ax3.plot(t, err_baseline, color=colors["Baseline"],
             alpha=0.6, linewidth=0.8, label="Baseline")
    ax3.plot(t, err_cnn,      color=colors["CNN 1D"],
             alpha=0.8, linewidth=0.8, label="CNN 1D")
    ax3.set_title("Erreurs absolues dans le temps")
    ax3.set_xlabel("Échantillons")
    ax3.set_ylabel("Erreur absolue")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Panneau 4 — scatter réel vs prédit
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(y_true, y_pred, alpha=0.3, s=8,
                color=colors["CNN 1D"], label="CNN 1D")
    lims = [min(y_true.min(), y_pred.min()),
            max(y_true.max(), y_pred.max())]
    ax4.plot(lims, lims, 'k--', linewidth=1.2, label="Prédiction parfaite")
    ax4.set_xlabel("Valeur réelle")
    ax4.set_ylabel("Valeur prédite")
    ax4.set_title("Réel vs Prédit (scatter)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f"CNN1D — Analyse comparative des erreurs — Capteur {sensor_idx}",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée → {save_path}")
    plt.show()