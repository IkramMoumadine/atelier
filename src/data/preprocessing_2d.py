import numpy as np
from sklearn.preprocessing import MinMaxScaler


def create_windows_2d(data, T_in=12, T_out=1, normalize=True):
    """
    Transforme les données complètes (tous les capteurs)
    en séquences pour un modèle CNN 2D.

    Paramètres :
    ------------
    data      : np.array, shape (timestamps, n_sensors)
    T_in      : int — taille de la fenêtre d'entrée
    T_out     : int — horizon de prédiction
    normalize : bool — normalisation MinMax [0, 1]

    Retour :
    --------
    X      : np.array, shape (samples, T_in, n_sensors)
    y      : np.array, shape (samples, n_sensors)
    scaler : MinMaxScaler ou None
    """

    scaler = None

    if normalize:
        scaler = MinMaxScaler()
        data = scaler.fit_transform(data)   # (timestamps, n_sensors)

    X, y = [], []

    for i in range(len(data) - T_in - T_out + 1):
        X.append(data[i:i + T_in, :])
        y.append(data[i + T_in, :])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y, scaler