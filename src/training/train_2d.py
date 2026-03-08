"""
train_2d.py
===========
Entraînement CNN 2D — configuration strictement identique au CNN 1D.

Identique à train.py :
  ✅ L1Loss (MAE)
  ✅ Adam lr=1e-3, weight_decay=1e-5
  ✅ ReduceLROnPlateau factor=0.5, patience=5
  ✅ EarlyStopping patience=15
  ✅ Gradient clipping max_norm=1.0
  ✅ Seed 42
  ✅ Même affichage métriques + dénormalisation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.models.cnn2d_model import CNN2D


# ─────────────────────────────────────────────────────────────────────────────
# Seed — identique CNN 1D
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    print(f"  Seed fixé à {seed} — résultats reproductibles")


# ─────────────────────────────────────────────────────────────────────────────
# Early Stopping — identique CNN 1D
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-5,
                 checkpoint_path: str = "best_model.pt"):
        self.patience        = patience
        self.min_delta       = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss       = np.inf
        self.counter         = 0
        self.stop            = False

    def __call__(self, val_loss: float, model: nn.Module):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
            torch.save(model.state_dict(), self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


# ─────────────────────────────────────────────────────────────────────────────
# Entraînement
# ─────────────────────────────────────────────────────────────────────────────

def train_cnn2d(
    splits: dict,
    T_in: int = 288,
    T_out: int = 1,
    n_channels: int = 5,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    dropout: float = 0.3,
    patience: int = 15,
    checkpoint_path: str = "best_model.pt",
    scaler=None,
    sensor_idx: int = 0,
    seed: int = 42,
) -> tuple:

    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice utilisé : {device}")

    def to_tensor(arr):
        return torch.tensor(arr, dtype=torch.float32)

    # splits["X_train"] shape : (N, 1, n_channels, T_in)
    X_train = to_tensor(splits["X_train"]).to(device)
    y_train = to_tensor(splits["y_train"]).to(device)
    X_val   = to_tensor(splits["X_val"]).to(device)
    y_val   = to_tensor(splits["y_val"]).to(device)
    X_test  = to_tensor(splits["X_test"]).to(device)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size, shuffle=False   # pas de shuffle — ordre temporel
    )

    model = CNN2D(T_in, T_out, n_channels=n_channels,
                  dropout=dropout).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Paramètres CNN 2D : {n_params:,}")

    # ── L1Loss — identique CNN 1D ─────────────────────────────────────────────
    criterion = nn.L1Loss()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    early_stopping = EarlyStopping(patience=patience,
                                   checkpoint_path=checkpoint_path)

    print("\n─── Début entraînement ───")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:03d}/{epochs} | "
                  f"train_loss={train_loss:.6f} | "
                  f"val_loss={val_loss:.6f} | lr={current_lr:.6f}")

        scheduler.step(val_loss)
        early_stopping(val_loss, model)
        if early_stopping.stop:
            print(f"\n  ⚡ Early stopping à l'epoch {epoch} "
                  f"(meilleure val_loss={early_stopping.best_loss:.6f})")
            break

    print("─── Fin entraînement ───\n")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"  Meilleur modèle rechargé depuis '{checkpoint_path}'")

    # ── Évaluation — identique CNN 1D ────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test).cpu().numpy()

    y_test_np  = splits["y_test"]
    # Baseline : dernier pas du canal vitesse (dim 0, feature 0, dernier t)
    y_baseline = np.tile(splits["X_test"][:, 0, 0, -1:], (1, T_out))

    rmse_base = np.sqrt(mean_squared_error(y_test_np, y_baseline))
    mae_base  = mean_absolute_error(y_test_np, y_baseline)
    rmse      = np.sqrt(mean_squared_error(y_test_np, y_pred))
    mae       = mean_absolute_error(y_test_np, y_pred)
    mse       = mean_squared_error(y_test_np, y_pred)
    mse_base  = mean_squared_error(y_test_np, y_baseline)

    gain_rmse = (rmse_base - rmse) / rmse_base * 100
    gain_mae  = (mae_base  - mae)  / mae_base  * 100

    epsilon   = 1e-8
    mape      = np.mean(np.abs((y_test_np - y_pred)     / (np.abs(y_test_np) + epsilon))) * 100
    mape_base = np.mean(np.abs((y_test_np - y_baseline) / (np.abs(y_test_np) + epsilon))) * 100
    gain_mape = (mape_base - mape) / mape_base * 100

    print("─── Évaluation sur données TEST ───")
    print(f"\n  {'Métrique':<10} {'Baseline':>12} {'CNN 2D':>12} {'Gain':>9}")
    print(f"  {'─'*47}")
    print(f"  {'RMSE':<10} {rmse_base:>12.6f} {rmse:>12.6f} {gain_rmse:>+8.1f}%")
    print(f"  {'MAE':<10} {mae_base:>12.6f} {mae:>12.6f} {gain_mae:>+8.1f}%")
    print(f"  {'MSE':<10} {mse_base:>12.6f} {mse:>12.6f}")
    print(f"  {'MAPE':<10} {mape_base:>11.2f}% {mape:>11.2f}% {gain_mape:>+8.1f}%")

    if gain_rmse < 5:
        verdict = "⚠️  Gain faible : signal très persistant"
    elif gain_rmse < 20:
        verdict = "✅  Gain modéré : le CNN 2D capture des patterns réels"
    else:
        verdict = "🚀  Gain fort : le CNN 2D apporte une vraie valeur prédictive"
    print(f"\n  {verdict}")

    if scaler is not None:
        from src.data.preprocessing import denormalize
        y_pred_orig = denormalize(y_pred.flatten(),     scaler, sensor_idx)
        y_test_orig = denormalize(y_test_np.flatten(),  scaler, sensor_idx)
        y_base_orig = denormalize(y_baseline.flatten(), scaler, sensor_idx)

        epsilon  = 1e-8
        mape_cnn = np.mean(np.abs((y_test_orig - y_pred_orig) /
                                  (np.abs(y_test_orig) + epsilon))) * 100
        mape_b   = np.mean(np.abs((y_test_orig - y_base_orig) /
                                  (np.abs(y_test_orig) + epsilon))) * 100

        print(f"\n  Valeurs dénormalisées (unité d'origine) :")
        print(f"  {'Métrique':<10} {'Baseline':>10} {'CNN 2D':>10}")
        print(f"  {'─'*32}")
        print(f"  {'RMSE':<10} "
              f"{np.sqrt(mean_squared_error(y_test_orig, y_base_orig)):>10.3f} "
              f"{np.sqrt(mean_squared_error(y_test_orig, y_pred_orig)):>10.3f}")
        print(f"  {'MSE':<10} "
              f"{mean_squared_error(y_test_orig, y_base_orig):>10.3f} "
              f"{mean_squared_error(y_test_orig, y_pred_orig):>10.3f}")
        print(f"  {'MAE':<10} "
              f"{mean_absolute_error(y_test_orig, y_base_orig):>10.3f} "
              f"{mean_absolute_error(y_test_orig, y_pred_orig):>10.3f}")
        print(f"  {'MAPE':<10} {mape_b:>9.2f}% {mape_cnn:>9.2f}%")

    print("\n──────────────────────────────────")
    return model, history