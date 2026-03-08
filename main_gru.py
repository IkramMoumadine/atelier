# main_gru.py — données data.npy (28224, 883, 1)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from src.training.train_gru import train_gru

# =============================
# Paramètres
# =============================
T_in             = 96
T_out            = 1
selected_sensors = [13, 537, 864]
target_sensor    = 13
epochs           = 20

# =============================
# Chargement & reshape
# =============================
data = np.load("data/PEMS07/data.npy")   # (28224, 883, 1)
data = data[:, :, 0]                      # (28224, 883)

print(f"Shape : {data.shape} | Min : {data.min():.2f} | Max : {data.max():.2f}")

# =============================
# Normalisation MinMaxScaler — un scaler par capteur
# =============================
scalers = {}
for i in selected_sensors:
    sc = MinMaxScaler()
    data[:, i] = sc.fit_transform(data[:, i].reshape(-1, 1)).flatten()
    scalers[i] = sc

# =============================
# Fenêtres multivariées (GRU)
# =============================
X, y = [], []
for i in range(len(data) - T_in):
    X.append(data[i:i+T_in, selected_sensors])
    y.append(data[i+T_in, target_sensor])

X = np.array(X)
y = np.array(y).reshape(-1, 1)

print(f"X shape : {X.shape} | y shape : {y.shape}")

# =============================
# Entraînement
# =============================
model, y_pred = train_gru(X, y, T_out=T_out, epochs=epochs)

# =============================
# y_test & graphique (valeurs normalisées)
# =============================
split_idx = int(0.8 * len(X))
y_test = y[split_idx:]

plt.figure(figsize=(10, 4))
plt.plot(y_test[:200],  label="Réel",           color="black")
plt.plot(y_pred[:200],  label="GRU (3 capteurs)", color="blue")
plt.legend()
plt.title("GRU Multivarié — Capteurs [13, 537, 864] → Prédiction capteur 13")
plt.xlabel("Pas de temps")
plt.ylabel("Valeur normalisée [0,1]")
plt.grid(True)
plt.tight_layout()
plt.show()

# # main_gru_improved.py

# from src.data.load_data import load_pems07
# from src.data.preprocessing import create_windows
# from sklearn.preprocessing import MinMaxScaler
# import numpy as np
# import matplotlib.pyplot as plt
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset

# # ==============================
# # 1️⃣ Définir le modèle GRU amélioré
# # ==============================
# class GRUModel(nn.Module):
#     def __init__(self, T_in, T_out, hidden_size=256, num_layers=2):
#         super().__init__()
#         self.gru = nn.GRU(
#             input_size=1,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True
#         )
#         self.fc = nn.Linear(hidden_size, T_out)

#     def forward(self, x):
#         x = x.unsqueeze(-1)  # (batch, T_in, 1)
#         out, _ = self.gru(x)
#         out = self.fc(out[:, -1, :])  # dernière sortie temporelle
#         return out

# # ==============================
# # 2️⃣ Fonction d'entraînement GRU
# # ==============================
# def train_gru(X, y, T_in=288, T_out=1, epochs=50, batch_size=64, lr=0.001):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print("Device utilisé :", device)

#     split_idx = int(0.8 * len(X))  # 80% train / 20% test
#     X_train, X_test = X[:split_idx], X[split_idx:]
#     y_train, y_test = y[:split_idx], y[split_idx:]

#     X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
#     y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
#     X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

#     train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

#     model = GRUModel(T_in, T_out).to(device)
#     criterion = nn.MSELoss()
#     optimizer = optim.Adam(model.parameters(), lr=lr)

#     print("\n--- Début entraînement GRU ---")
#     for epoch in range(epochs):
#         model.train()
#         running_loss = 0
#         for xb, yb in train_loader:
#             xb, yb = xb.to(device), yb.to(device)
#             optimizer.zero_grad()
#             outputs = model(xb)
#             loss = criterion(outputs, yb)
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item()
#         print(f"Epoch {epoch+1}/{epochs} | Loss : {running_loss/len(train_loader):.6f}")
#     print("--- Fin entraînement GRU ---")

#     model.eval()
#     with torch.no_grad():
#         y_pred = model(X_test_tensor).cpu().numpy()

#     from sklearn.metrics import mean_squared_error, mean_absolute_error
#     mse = mean_squared_error(y_test, y_pred)
#     mae = mean_absolute_error(y_test, y_pred)
#     rmse = np.sqrt(mse)
#     print("----- Évaluation GRU -----")
#     print("MSE :", mse)
#     print("RMSE :", rmse)
#     print("MAE :", mae)

#     return model, y_pred, y_test

# # ==============================
# # 3️⃣ Charger et normaliser les données
# # ==============================
# data_npz = load_pems07("data/PEMS07/PEMS07.npz")
# data = data_npz['data']

# T_in = 288   # 1 jour
# T_out = 1
# sensor_idx = 0

# signal = data[:, sensor_idx].reshape(-1, 1)

# # Normalisation
# scaler = MinMaxScaler()
# signal_scaled = scaler.fit_transform(signal)
# data[:, sensor_idx] = signal_scaled.flatten()

# # Créer les fenêtres
# X, y = create_windows(data, sensor_idx, T_in, T_out)

# # ==============================
# # 4️⃣ Entraîner le GRU amélioré
# # ==============================
# model, y_pred, y_test = train_gru(X, y, T_in=T_in, T_out=T_out, epochs=50, batch_size=64)

# # Revenir aux vraies valeurs
# y_pred_original = scaler.inverse_transform(y_pred)
# y_test_original = scaler.inverse_transform(y_test)

# print("Premières vraies prédictions :")
# print(y_pred_original[:5])

# # ==============================
# # 5️⃣ Graphique Réel vs Prédit
# # ==============================
# plt.figure(figsize=(12,5))
# plt.plot(y_test_original[:500], label="Réel")    # premiers 500 points
# plt.plot(y_pred_original[:500], label="Prédit")
# plt.legend()
# plt.title("GRU amélioré - Réel vs Prédit")
# plt.show()



""" from src.data.load_data import load_pems07
from src.data.preprocessing import create_windows
from src.training.train_gru import train_gru
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import matplotlib.pyplot as plt

# 1️⃣ Charger les données
data_npz = load_pems07("data/PEMS07/PEMS07.npz")
data = data_npz['data']

T_in = 24
T_out = 1
sensor_idx = 0

# 2️⃣ Extraire signal
signal = data[:, sensor_idx].reshape(-1, 1)

# 3️⃣ Split AVANT normalisation
split_idx = int(0.8 * len(signal))
train_signal = signal[:split_idx]
test_signal = signal[split_idx:]

# 4️⃣ Normalisation
scaler = MinMaxScaler()

train_signal = scaler.fit_transform(train_signal)
test_signal = scaler.transform(test_signal)

signal_scaled = np.concatenate([train_signal, test_signal], axis=0)

data[:, sensor_idx] = signal_scaled.flatten()

# 5️⃣ Créer fenêtres
X, y = create_windows(data, sensor_idx, T_in, T_out)

# 6️⃣ Entraîner GRU (30 epochs)
model, y_pred, y_test = train_gru(X, y, T_in=T_in, T_out=T_out, epochs=30)

# 7️⃣ Revenir aux vraies valeurs
y_pred_original = scaler.inverse_transform(y_pred)
y_test_original = scaler.inverse_transform(y_test)

print("Premières vraies prédictions :")
print(y_pred_original[:5])

# 8️⃣ Graphique
plt.plot(y_test_original[:200], label="Réel")
plt.plot(y_pred_original[:200], label="Prédit")
plt.legend()
plt.title("GRU - Réel vs Prédit")
plt.show()
 """












""" from src.data.load_data import load_pems07
from src.data.preprocessing import create_windows
from src.training.train_gru import train_gru
import matplotlib.pyplot as plt

# 1️⃣ Charger les données
data_npz = load_pems07("data/PEMS07/PEMS07.npz")
data = data_npz['data']

T_in = 12
T_out = 1
sensor_idx = 0

# 2️⃣ Créer fenêtres directement (pas de normalisation)
X, y = create_windows(data, sensor_idx, T_in, T_out)

# 3️⃣ Entraîner GRU (30 epochs)
model, y_pred, y_test = train_gru(X, y, T_in=T_in, T_out=T_out, epochs=30)

print("Premières prédictions :")
print(y_pred[:5])

# 4️⃣ Graphique
plt.plot(y_test[:200], label="Réel")
plt.plot(y_pred[:200], label="Prédit")
plt.legend()
plt.title("GRU - Réel vs Prédit (sans normalisation)")
plt.show() """













