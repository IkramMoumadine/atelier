"""
main.py
=======
Pipeline complet CNN 1D — Normalisation par capteur.
Config unifiée : T_in=12, epochs=50, batch=64, lr=1e-3, seed=42
"""

import os
import numpy as np
import torch

from src.data.load_data      import load_pems07
from src.data.preprocessing  import (normalize_single_sensor,
                                     build_temporal_features,
                                     create_windows, temporal_split)
from src.training.train      import train_cnn
from src.utils.visualization import (plot_sensor_3days, plot_loss_curves,
                                     plot_predictions, plot_error_comparison)
from metrics_diagnostics     import plot_all_diagnostics

os.makedirs('results/cnn1d', exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparamètres — CONFIG UNIFIÉE ✅
# ─────────────────────────────────────────────────────────────────────────────
FILE_PATH        = "data/PEMS07/data.npy"
SENSOR_IDX       = 13
T_IN             = 12       # ✅ identique aux autres modèles
T_OUT            = 1        # ✅ horizon 5 min
N_CHANNELS       = 5
INTERVAL_MINUTES = 5
EPOCHS           = 50       # ✅ uniformisé (était 100)
BATCH_SIZE       = 64       # ✅ identique
LR               = 1e-3    # ✅ identique
DROPOUT          = 0.3
PATIENCE         = 10       # ✅ réduit proportionnellement (50 epochs)
CHECKPOINT       = "results/cnn1d/best_model.pt"
SEED             = 42       # ✅ reproductibilité

# ─────────────────────────────────────────────────────────────────────────────
# 1. Chargement
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("ÉTAPE 1 — Chargement des données")
print("=" * 60)
data = load_pems07(FILE_PATH)

sensor_raw = data[:, SENSOR_IDX]
diff       = np.diff(sensor_raw)
print(f"\nCapteur sélectionné     : {SENSOR_IDX}")
print(f"Min capteur             : {sensor_raw.min():.3f}")
print(f"Max capteur             : {sensor_raw.max():.3f}")
print(f"Moyenne capteur         : {sensor_raw.mean():.3f}")
print(f"Écart-type capteur      : {sensor_raw.std():.4f}")
print(f"Variation moyenne /pas  : {np.abs(diff).mean():.4f}")
print(f"% variations < 0.1     : {(np.abs(diff) < 0.1).mean()*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Visualisation signal brut — 3 jours
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 2 — Visualisation du capteur sur 3 jours")
plot_sensor_3days(
    data, sensor_idx=SENSOR_IDX,
    interval=INTERVAL_MINUTES,
    save_path='results/cnn1d/signal_3jours.png'
)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Normalisation MinMax — PAR CAPTEUR (train only → pas de data leakage)
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 3 — Normalisation MinMax par capteur")
data_norm, scaler = normalize_single_sensor(
    data,
    sensor_idx  = SENSOR_IDX,
    train_ratio = 0.7          # ✅ cohérent avec le split 70/10/20
)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Features temporelles sin/cos
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 4 — Génération des features temporelles sin/cos")
temporal_feats = build_temporal_features(
    n_timestamps     = data_norm.shape[0],
    interval_minutes = INTERVAL_MINUTES
)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Fenêtres glissantes multi-canaux
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 5 — Création des fenêtres glissantes multi-canaux")
X, y = create_windows(
    data_norm, temporal_feats,
    sensor_idx = SENSOR_IDX,
    T_in       = T_IN,
    T_out      = T_OUT
)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Split temporel 70 / 10 / 20 ✅
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 6 — Split temporel (70 / 10 / 20)")
splits = temporal_split(X, y, train_ratio=0.7, val_ratio=0.1)

# ─────────────────────────────────────────────────────────────────────────────
# 7. Entraînement
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 7 — Entraînement du CNN 1D")
print(f"  Config : T_in={T_IN} | epochs={EPOCHS} | batch={BATCH_SIZE} | "
      f"lr={LR} | seed={SEED}")
model, history = train_cnn(
    splits,
    T_in            = T_IN,
    T_out           = T_OUT,
    n_channels      = N_CHANNELS,
    epochs          = EPOCHS,
    batch_size      = BATCH_SIZE,
    lr              = LR,
    dropout         = DROPOUT,
    patience        = PATIENCE,
    checkpoint_path = CHECKPOINT,
    scaler          = scaler,
    sensor_idx      = SENSOR_IDX,
    seed            = SEED,
)

# ─────────────────────────────────────────────────────────────────────────────
# 8. Visualisations classiques
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 8 — Visualisations")

plot_loss_curves(history, save_path='results/cnn1d/loss.png')

plot_predictions(
    model, splits["X_test"], splits["y_test"],
    sensor_idx = SENSOR_IDX,
    n_samples  = 5000,
    scaler     = scaler,
    save_path  = 'results/cnn1d/predictions.png'
)

X_test_tensor = torch.tensor(splits["X_test"], dtype=torch.float32)
model.eval()
with torch.no_grad():
    y_pred_norm = model(X_test_tensor).cpu().numpy()   # shape (N, 1)

y_baseline_viz = np.tile(splits["X_test"][:, 0, -1:], (1, T_OUT))

plot_error_comparison(
    splits["y_test"], y_pred_norm, y_baseline_viz,
    sensor_idx = SENSOR_IDX,
    scaler     = scaler,
    save_path  = 'results/cnn1d/error_comparison.png'
)

# ─────────────────────────────────────────────────────────────────────────────
# 9. Métriques complètes + diagnostics
# ─────────────────────────────────────────────────────────────────────────────
print("\nÉTAPE 9 — Métriques complètes & diagnostics")

y_true_norm = splits["y_test"]   # shape (N, 1)

def denormalize(y_norm, scaler):
    """Dénormalise avec scaler mono-capteur MinMax."""
    return scaler.inverse_transform(
        y_norm.reshape(-1, 1)
    ).ravel()

y_true_denorm = denormalize(y_true_norm, scaler)
y_pred_denorm = denormalize(y_pred_norm, scaler)

print(f"\n  Vérification dénormalisation capteur {SENSOR_IDX} :")
print(f"  y_true — min={y_true_denorm.min():.1f} | "
      f"max={y_true_denorm.max():.1f} | "
      f"mean={y_true_denorm.mean():.1f} veh/h")
print(f"  y_pred — min={y_pred_denorm.min():.1f} | "
      f"max={y_pred_denorm.max():.1f} | "
      f"mean={y_pred_denorm.mean():.1f} veh/h")

plot_all_diagnostics(
    y_true_norm    = y_true_norm,
    y_pred_norm    = y_pred_norm,
    y_true_denorm  = y_true_denorm,
    y_pred_denorm  = y_pred_denorm,
    steps_per_hour = 60 // INTERVAL_MINUTES,
    save_dir       = "results/cnn1d",
)

# ─────────────────────────────────────────────────────────────────────────────
# ✅ Fin
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n✅ Pipeline terminé — Capteur {SENSOR_IDX} | "
      f"T_in={T_IN} | epochs={EPOCHS} | seed={SEED}")
print(f"   Résultats dans results/cnn1d/")