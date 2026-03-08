# src/training/train_gru.py

import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.models.gru_model import GRUModel


def train_gru(X, y, T_out=1, epochs=20, batch_size=64, lr=0.001):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor  = torch.tensor(X_test,  dtype=torch.float32).to(device)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    input_size = X.shape[2]  # nombre de capteurs en entrée
    model = GRUModel(input_size=input_size, T_out=T_out).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print("\n--- Début entraînement GRU ---")

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch+1}/{epochs} | Loss train : {epoch_loss:.6f}")

    print("--- Fin entraînement GRU ---\n")

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).cpu().numpy()

    # Retourne uniquement les prédictions (y_test géré dans le script principal)
    return model, y_pred

""" from src.models.gru_model import GRUModel
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def train_gru(X, y, T_in=24, T_out=1, epochs=10, batch_size=64):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    split_idx = int(0.8 * len(X)) # 80% pour entraînement, 20% pour test

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False) # pas de shuffle en  séries temporelles

    model = GRUModel(T_in, T_out).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n--- Début entraînement GRU ---")

    for epoch in range(epochs): # boucle d'entraînement

        model.train()
        running_loss = 0

        for xb, yb in train_loader:

            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()

            outputs = model(xb)

            loss = criterion(outputs, yb)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss : {running_loss:.6f}")

    print("--- Fin entraînement GRU ---")

    model.eval()

    with torch.no_grad(): #désactive le calcul de gradient → plus rapide
        y_pred = model(X_test).cpu().numpy()

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print("----- Évaluation GRU -----")
    print("MSE :", mse)
    print("RMSE :", rmse)
    print("MAE :", mae)

    return model, y_pred, y_test """