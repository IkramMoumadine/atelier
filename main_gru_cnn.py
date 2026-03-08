# compare_gru_cnn.py — données data.npy (28224, 883, 1)
# GRU multivarié (capteurs 13, 537, 864) vs CNN univarié (capteur 13)
# Métriques : MSE, RMSE, MAE, MAPE

import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch

from src.training.train_gru import train_gru
from src.training.train import train_cnn

# =============================
# Seed — reproductibilité
# =============================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =============================
# Paramètres
# =============================
T_in          = 12                   #au lieu de 96
T_out         = 1
epochs        = 20
GRU_SENSORS   = [13, 537, 864]
TARGET_SENSOR = 13

# =============================
# Chargement & reshape
# =============================
data = np.load("data/PEMS07/data.npy")   # (28224, 883, 1)
data = data[:, :, 0].copy()              # (28224, 883)

print(f"Shape : {data.shape} | Min : {data.min():.2f} | Max : {data.max():.2f}")

# =============================
# Normalisation MinMaxScaler [0,1] — un scaler par capteur
# =============================
scalers = {}
for i in GRU_SENSORS:
    sc = MinMaxScaler()
    data[:, i] = sc.fit_transform(data[:, i].reshape(-1, 1)).flatten()
    scalers[i] = sc

# =============================
# Fenêtres GRU — multivarié (capteurs 13, 537, 864)
# =============================
X_gru, y_gru = [], []
for i in range(len(data) - T_in):
    X_gru.append(data[i:i+T_in, GRU_SENSORS])
    y_gru.append(data[i+T_in, TARGET_SENSOR])

X_gru = np.array(X_gru)
y_gru = np.array(y_gru).reshape(-1, 1)

# =============================
# Fenêtres CNN — univarié (capteur 13)
# =============================
X_cnn, y_cnn = [], []
for i in range(len(data) - T_in):
    X_cnn.append(data[i:i+T_in, TARGET_SENSOR])
    y_cnn.append(data[i+T_in, TARGET_SENSOR])

X_cnn = np.array(X_cnn)
y_cnn = np.array(y_cnn).reshape(-1, 1)

print(f"X_gru : {X_gru.shape} | X_cnn : {X_cnn.shape}")

# =============================
# y_test commun (capteur 13, normalisé)
# =============================
split_idx = int(0.8 * len(X_cnn))
y_test = y_cnn[split_idx:]

# =============================
# Entraînement GRU
# =============================
model_gru, y_pred_gru = train_gru(X_gru, y_gru, T_out=T_out, epochs=epochs)

# =============================
# Entraînement CNN
# =============================
model_cnn = train_cnn(X_cnn, y_cnn, T_in=T_in, T_out=T_out, epochs=epochs)

X_test_cnn_tensor = torch.tensor(X_cnn[split_idx:], dtype=torch.float32)
model_cnn.eval()
with torch.no_grad():
    y_pred_cnn = model_cnn(X_test_cnn_tensor).numpy()

# =============================
# MAPE — avec masque sur les zéros pour éviter division par zéro
# =============================
def mape(y_true, y_pred, epsilon=1e-8):
    mask = y_true.flatten() > epsilon
    y_true_f = y_true.flatten()[mask]
    y_pred_f = y_pred.flatten()[mask]
    return np.mean(np.abs((y_true_f - y_pred_f) / y_true_f)) * 100

# =============================
# Métriques
# =============================
def print_metrics(name, y_true, y_pred):
    mse      = mean_squared_error(y_true, y_pred)
    rmse     = np.sqrt(mse)
    mae      = mean_absolute_error(y_true, y_pred)
    mape_val = mape(y_true, y_pred)
    print(f"\n----- Évaluation {name} -----")
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"MAPE : {mape_val:.2f}%")

print_metrics("GRU (multivarié — capteurs 13, 537, 864)", y_test, y_pred_gru)
print_metrics("CNN (univarié   — capteur 13)",             y_test, y_pred_cnn)

# =============================
# Graphique comparatif
# =============================
plt.figure(figsize=(12, 5))
plt.plot(y_test[:200],     label="Réel",                         color="green",  linewidth=1.5)
plt.plot(y_pred_gru[:200], label="GRU (multivarié, 13,537,864)", color="blue", linewidth=1.2)
plt.plot(y_pred_cnn[:200], label="CNN (univarié, 13)",            color="red",    linewidth=1.2)

plt.legend()
plt.title("Comparaison GRU vs CNN — Prédiction trafic capteur 13\n"
          "(GRU : multivarié [13,537,864]  |  CNN : univarié [13])")
plt.xlabel("Pas de temps")
plt.ylabel("Valeur normalisée [0,1]")
plt.grid(True)
plt.tight_layout()
plt.show()