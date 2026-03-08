"""
load_data.py
============
Chargement des données PEMS07.
Supporte deux formats :
  - .npz  (ancien dataset z-scoré,  shape (T, N))
  - .npy  (vrai dataset brut,       shape (T, N, 1) ou (T, N))
"""

import numpy as np


def _fill_nan(data: np.ndarray) -> np.ndarray:
    """Interpolation linéaire par capteur pour combler les NaN."""
    for col in range(data.shape[1]):
        series = data[:, col].copy()
        nans   = np.isnan(series)
        if nans.any():
            idx = np.arange(len(series))
            series[nans] = np.interp(idx[nans], idx[~nans], series[~nans])
            data[:, col] = series
    return data


def load_pems07(file_path: str) -> np.ndarray:
    """
    Charge le dataset PEMS07 depuis un fichier .npz ou .npy.

    Formats supportés :
    -------------------
    .npz : archive numpy multi-tableaux
           clé 'data', shape (T, N) ou (T, N, F)
    .npy : tableau numpy binaire
           shape (T, N) ou (T, N, 1)

    Retour
    ------
    data : np.ndarray, shape (T, N), dtype float64
           T = timestamps, N = capteurs, valeurs brutes ou normalisées
    """

    if file_path.endswith('.npz'):
        archive = np.load(file_path)
        print("Clés disponibles :", archive.files)
        for key in archive.files:
            arr = archive[key]
            print(f"  [{key}] shape={arr.shape} | dtype={arr.dtype} "
                  f"| min={np.nanmin(arr):.3f} | max={np.nanmax(arr):.3f} "
                  f"| NaN={np.isnan(arr).sum()}")
        data = archive['data']

    elif file_path.endswith('.npy'):
        data = np.load(file_path)
        print(f"Fichier .npy chargé : shape={data.shape} | dtype={data.dtype} "
              f"| min={np.nanmin(data):.3f} | max={np.nanmax(data):.3f} "
              f"| NaN={np.isnan(data).sum()}")

    else:
        raise ValueError(f"Format non supporté : {file_path}. "
                         f"Utilisez .npz ou .npy")

    # ── Réduction à 2D si nécessaire ─────────────────────────────────────────
    if data.ndim == 3:
        print(f"Données 3D détectées {data.shape} → on garde la feature 0.")
        data = data[:, :, 0]          # (T, N, F) → (T, N)

    if data.ndim != 2:
        raise ValueError(f"Shape inattendu après réduction : {data.shape}")

    # ── Gestion des NaN ──────────────────────────────────────────────────────
    nan_count = np.isnan(data).sum()
    if nan_count > 0:
        print(f"⚠ {nan_count} NaN détectés → interpolation linéaire.")
        data = _fill_nan(data)

    # ── Résumé ───────────────────────────────────────────────────────────────
    n_days = data.shape[0] // 288
    print(f"\nDonnées chargées : {data.shape[0]} timestamps "
          f"({n_days} jours) | {data.shape[1]} capteurs")
    print(f"  min={data.min():.3f} | max={data.max():.3f} | "
          f"mean={data.mean():.3f} | std={data.std():.3f}")

    return data.astype(np.float64)