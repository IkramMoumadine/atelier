# src/data/preprocessing_gcn.py
import numpy as np

def compute_adjacency_matrix(sensor_info, threshold=0.5):
    """
    Crée la matrice d'adjacence du graphe à partir des coordonnées des capteurs.
    sensor_info : np.array shape (n_sensors, 2) -> [latitude, longitude]
    threshold : distance maximale normalisée pour créer un lien
    """
    n_sensors = sensor_info.shape[0]
    A = np.zeros((n_sensors, n_sensors))
    
    for i in range(n_sensors):
        for j in range(n_sensors):
            if i != j:
                dist = np.linalg.norm(sensor_info[i] - sensor_info[j])
                if dist <= threshold:
                    A[i, j] = 1
    return A

def create_windows_gcn(data, T_in=12, T_out=1):
    """
    Prépare les fenêtres pour GCN spatio-temporel.
    data shape: (timestamps, n_sensors)
    X shape: (samples, T_in, n_sensors, features=1)
    y shape: (samples, n_sensors)
    """
    X, y = [], []
    for i in range(len(data) - T_in - T_out + 1):
        X.append(data[i:i+T_in, :, np.newaxis])  # add feature dim
        y.append(data[i+T_in, :])
    return np.array(X), np.array(y)