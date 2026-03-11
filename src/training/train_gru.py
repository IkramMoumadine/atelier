# src/training/train_gru.py

import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.models.gru_model import GRUModel


def train_gru(X, y, T_out=1, epochs=50, batch_size=64, lr=0.001):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    # ── Split 70/10/20 — identique aux CNN ──
    n         = len(X)
    train_end = int(0.7 * n)
    val_end   = int(0.8 * n)

    X_train, y_train = X[:train_end],        y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:],          y[val_end:]

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32).to(device)
    y_val_t   = torch.tensor(y_val,   dtype=torch.float32).to(device)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32).to(device)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size, shuffle=False
    )

    input_size = X.shape[2]
    model      = GRUModel(input_size=input_size, T_out=T_out).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_state    = None

    print("\n--- Début entraînement GRU ---")

    for epoch in range(epochs):

        # ── Train ──
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        avg_train = running_loss / len(train_loader.dataset)
        train_losses.append(avg_train)

        # ── Validation ──
        model.eval()
        with torch.no_grad():
            avg_val = criterion(model(X_val_t), y_val_t).item()
        val_losses.append(avg_val)

        scheduler.step(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"  Epoch {epoch+1:02d}/{epochs} "
              f"| Train : {avg_train:.6f} "
              f"| Val   : {avg_val:.6f}")

    print("--- Fin entraînement GRU ---\n")

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).cpu().numpy()

    return model, y_pred, y_test, train_losses, val_losses