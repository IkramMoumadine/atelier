import numpy as np
import matplotlib.pyplot as plt
import torch


def plot_predictions(model, X_test, y_test, device,
                     sensor_idx=0, n_samples=200,
                     scaler=None, save_path=None):
    """
    Visualise les prédictions CNN2D vs valeurs réelles pour un capteur donné.
    2 sous-graphes : courbe Réel/Prédit + résidus.

    Paramètres :
    ------------
    model      : CNN2D entraîné
    X_test     : np.array (samples, T_in, n_sensors)
    y_test     : np.array (samples, n_sensors)
    device     : torch.device
    sensor_idx : int — capteur à visualiser
    n_samples  : int — nombre de points
    scaler     : MinMaxScaler ou None — dénormalisation
    save_path  : str ou None
    """

    model.eval()

    X_tensor = torch.tensor(X_test[:n_samples], dtype=torch.float32).to(device)
    with torch.no_grad():
        y_pred = model(X_tensor).cpu().numpy()

    y_true = y_test[:n_samples].copy()

    if scaler is not None:
        y_pred = scaler.inverse_transform(y_pred)
        y_true = scaler.inverse_transform(y_true)

    pred_s = y_pred[:, sensor_idx]
    true_s = y_true[:, sensor_idx]

    mae  = np.mean(np.abs(pred_s - true_s))
    rmse = np.sqrt(np.mean((pred_s - true_s) ** 2))
    ss_res = np.sum((true_s - pred_s) ** 2)
    ss_tot = np.sum((true_s - np.mean(true_s)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')

    fig, axes = plt.subplots(2, 1, figsize=(14, 8),
                             gridspec_kw={'height_ratios': [3, 1]})

    # Réel vs Prédit
    ax1 = axes[0]
    ax1.plot(true_s, label='Réel',   color='steelblue', linewidth=1.5, alpha=0.9)
    ax1.plot(pred_s, label='Prédit', color='tomato',    linewidth=1.5,
             linestyle='--', alpha=0.85)
    ax1.fill_between(range(n_samples), true_s, pred_s,
                     alpha=0.12, color='orange', label='Écart')
    ax1.set_title(f'CNN2D — Capteur {sensor_idx} | '
                  f'MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}',
                  fontsize=13, fontweight='bold')
    ax1.set_ylabel('Débit de trafic', fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.4)

    # Résidus
    ax2 = axes[1]
    residuals = true_s - pred_s
    ax2.bar(range(n_samples), residuals,
            color=np.where(residuals >= 0, 'steelblue', 'tomato'),
            alpha=0.7, width=1.0)
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_xlabel('Échantillon (test set)', fontsize=11)
    ax2.set_ylabel('Résidu (réel − prédit)', fontsize=11)
    ax2.set_title('Résidus', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée → {save_path}")
    plt.show()


def plot_loss_curve(history, save_path=None):
    """
    Trace la courbe train/val loss avec marquage de la meilleure epoch.

    Paramètres :
    ------------
    history   : dict {'train_loss': [...], 'val_loss': [...]}
    save_path : str ou None
    """

    train_loss = history['train_loss']
    val_loss   = history['val_loss']
    epochs     = range(1, len(train_loss) + 1)

    best_epoch = int(np.argmin(val_loss)) + 1
    best_val   = min(val_loss)

    plt.figure(figsize=(9, 4))
    plt.plot(epochs, train_loss, label='Train Loss', color='steelblue', linewidth=2)
    plt.plot(epochs, val_loss,   label='Val Loss',   color='tomato',    linewidth=2)
    plt.axvline(best_epoch, color='green', linestyle='--', alpha=0.7,
                label=f'Best epoch ({best_epoch}) — val={best_val:.6f}')
    plt.scatter([best_epoch], [best_val], color='green', zorder=5, s=60)
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('MSE Loss', fontsize=11)
    plt.title("CNN2D — Courbe d'apprentissage", fontsize=13, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Courbe loss sauvegardée → {save_path}")
    plt.show()


def plot_multi_sensors(model, X_test, y_test, device,
                       sensor_indices=None, n_samples=200,
                       scaler=None, save_path=None):
    """
    Visualise les prédictions pour plusieurs capteurs en une seule figure.

    Paramètres :
    ------------
    sensor_indices : list[int] ou None (défaut : [0, 1, 2, 3])
    """

    if sensor_indices is None:
        sensor_indices = [0, 1, 2, 3]

    model.eval()
    X_tensor = torch.tensor(X_test[:n_samples], dtype=torch.float32).to(device)
    with torch.no_grad():
        y_pred = model(X_tensor).cpu().numpy()

    y_true = y_test[:n_samples].copy()

    if scaler is not None:
        y_pred = scaler.inverse_transform(y_pred)
        y_true = scaler.inverse_transform(y_true)

    n_plots = len(sensor_indices)
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    for ax, idx in zip(axes, sensor_indices):
        pred = y_pred[:, idx]
        true = y_true[:, idx]
        mae  = np.mean(np.abs(pred - true))
        rmse = np.sqrt(np.mean((pred - true) ** 2))

        ax.plot(true, label='Réel',   color='steelblue', linewidth=1.5, alpha=0.9)
        ax.plot(pred, label='Prédit', color='tomato',    linewidth=1.5,
                linestyle='--', alpha=0.85)
        ax.set_title(f'Capteur {idx} | MAE={mae:.4f}  RMSE={rmse:.4f}', fontsize=11)
        ax.set_ylabel('Débit', fontsize=10)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.4)

    axes[-1].set_xlabel('Échantillon (test set)', fontsize=11)
    fig.suptitle('CNN2D — Prédictions multi-capteurs', fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure multi-capteurs sauvegardée → {save_path}")
    plt.show()


def plot_attention_weights(model, X_test, device,
                           n_samples=100, save_path=None):
    """
    Visualise les poids d'attention spatiale moyens sur n_samples.
    Montre quels capteurs le modèle juge les plus importants.

    Paramètres :
    ------------
    model     : CNN2D entraîné (avec return_attention=True)
    X_test    : np.array (samples, T_in, n_sensors)
    device    : torch.device
    n_samples : int — nombre de samples pour moyenner les poids
    save_path : str ou None
    """

    model.eval()
    X_tensor = torch.tensor(X_test[:n_samples], dtype=torch.float32).to(device)

    with torch.no_grad():
        _, attn_weights = model(X_tensor, return_attention=True)

    # Moyenne sur les n_samples → (n_sensors,)
    mean_weights = attn_weights.cpu().numpy().mean(axis=0)
    n_sensors    = len(mean_weights)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    # ── Barplot des poids ────────────────────────────────────────
    ax1 = axes[0]
    colors = plt.cm.RdYlGn(mean_weights / mean_weights.max())
    bars = ax1.bar(range(n_sensors), mean_weights, color=colors, width=1.0)
    ax1.set_xlabel('Index capteur', fontsize=11)
    ax1.set_ylabel('Poids d\'attention moyen', fontsize=11)
    ax1.set_title('Attention spatiale — Importance des capteurs', fontsize=13, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4, axis='y')

    # Annoter le top 5
    top5_idx = np.argsort(mean_weights)[-5:][::-1]
    for idx in top5_idx:
        ax1.annotate(f'#{idx}',
                     xy=(idx, mean_weights[idx]),
                     xytext=(0, 4), textcoords='offset points',
                     ha='center', fontsize=8, color='darkgreen', fontweight='bold')

    # ── Heatmap des poids (vue condensée) ───────────────────────
    ax2 = axes[1]
    im = ax2.imshow(mean_weights.reshape(1, -1), aspect='auto',
                    cmap='RdYlGn', interpolation='nearest')
    ax2.set_xlabel('Index capteur', fontsize=11)
    ax2.set_yticks([])
    ax2.set_title('Heatmap d\'attention', fontsize=11)
    plt.colorbar(im, ax=ax2, orientation='horizontal', pad=0.3, shrink=0.6)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Attention weights sauvegardés → {save_path}")
    plt.show()

    # Afficher le top 10
    top10 = np.argsort(mean_weights)[-10:][::-1]
    print("Top 10 capteurs les plus importants :")
    for rank, idx in enumerate(top10, 1):
        print(f"  {rank}. Capteur {idx:3d} — poids = {mean_weights[idx]:.6f}")