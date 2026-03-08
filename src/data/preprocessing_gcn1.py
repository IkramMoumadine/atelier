import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
from geopy.distance import geodesic


class TrafficDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def load_data(data_path, station_path, window_size=12):

    df = pd.read_csv(data_path)
    station_info = pd.read_csv(station_path)

    df = df.pivot(index="Timestamp", columns="Station", values="Speed")
    df = df.fillna(method="ffill")

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df.values)

    X = []
    Y = []

    for i in range(len(data_scaled) - window_size):
        X.append(data_scaled[i:i+window_size])
        Y.append(data_scaled[i+window_size])

    X = np.array(X)
    Y = np.array(Y)

    # reshape pour CNN + GCN
    # (samples, 1, window, nodes)
    X = X.reshape(X.shape[0], 1, window_size, X.shape[2])

    return X, Y, station_info, scaler


def build_adjacency_matrix(station_info, threshold_km=5):

    n = len(station_info)
    A = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                coord_i = (station_info.loc[i, "Latitude"],
                           station_info.loc[i, "Longitude"])
                coord_j = (station_info.loc[j, "Latitude"],
                           station_info.loc[j, "Longitude"])

                dist = geodesic(coord_i, coord_j).km

                if dist <= threshold_km:
                    A[i, j] = 1

    return torch.tensor(A, dtype=torch.float32)