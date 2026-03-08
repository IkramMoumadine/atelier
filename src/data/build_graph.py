import pandas as pd
import numpy as np
from geopy.distance import geodesic

def build_adjacency_matrix(path, threshold_km=3):
    df = pd.read_csv(path)
    coords = list(zip(df["Latitude"], df["Longitude"]))
    N = len(coords)
    A = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            if i != j:
                dist = geodesic(coords[i], coords[j]).km
                if dist <= threshold_km:
                    A[i, j] = 1
    return A