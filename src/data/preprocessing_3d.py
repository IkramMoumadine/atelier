import numpy as np

def create_windows_3d(data, T_in=20, T_out=1):
    """
    Crée des fenêtres 3D pour CNN3D.
    
    data shape: (time_steps, n_sensors)
    Retour:
        X shape: (samples, 1, T_in, n_sensors, 1)
        y shape: (samples, n_sensors)
    """

    X, y = [], []
    total_time = data.shape[0]

    for i in range(total_time - T_in - T_out):
        X.append(data[i:i+T_in])
        y.append(data[i+T_in:i+T_in+T_out])

    X = np.array(X)
    y = np.array(y)

    # Ajouter dimensions pour Conv3D
    X = X[:, np.newaxis, :, :, np.newaxis]

    # Supprimer dimension T_out si = 1
    y = y.squeeze()

    return X, y