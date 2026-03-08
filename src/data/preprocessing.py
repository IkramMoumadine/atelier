"""
preprocessing.py
================
Prépare les données PEMS07 pour l'entraînement du CNN 1D :
  1. Normalisation MinMax PAR CAPTEUR (fit sur train uniquement)
  2. Génération des features temporelles sin/cos (heure + jour de semaine)
  3. Création des fenêtres glissantes multi-canaux
  4. Split temporel train / validation / test (pas de shuffle)

Pourquoi sin/cos pour encoder le temps ?
─────────────────────────────────────────
  L'heure 23h et 0h sont proches dans la réalité, mais une valeur entière
  (23 vs 0) les éloigne de 23 unités. En encodant via sin(2π·h/24) et
  cos(2π·h/24), elles se retrouvent proches sur le cercle trigonométrique.
  Même logique pour le jour de la semaine (cycle de 7 jours).
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation PAR CAPTEUR
# ─────────────────────────────────────────────────────────────────────────────

def normalize_single_sensor(data: np.ndarray,
                             sensor_idx: int,
                             train_ratio: float = 0.7) -> tuple:
    """
    Normalise MinMax UN SEUL capteur, fit uniquement sur le train.

    Paramètres
    ----------
    data        : np.ndarray shape (T, N) — données brutes tous capteurs
    sensor_idx  : index du capteur à normaliser
    train_ratio : fraction utilisée pour fitter le scaler (évite data leakage)

    Retour
    ------
    data_norm : np.ndarray shape (T, N) — données avec colonne capteur normalisée
    scaler    : MinMaxScaler fitté sur le train du capteur (1 feature)
    """
    sensor_signal = data[:, sensor_idx].reshape(-1, 1)   # shape (T, 1)
    n_train       = int(len(sensor_signal) * train_ratio)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(sensor_signal[:n_train])                  # fit sur train seul

    sensor_norm = scaler.transform(sensor_signal)        # shape (T, 1)

    # Recopie dans data_norm — on ne normalise QUE la colonne du capteur
    data_norm = data.copy().astype(np.float64)
    data_norm[:, sensor_idx] = sensor_norm.ravel()

    print(f"  Capteur {sensor_idx} normalisé")
    print(f"  min_train = {scaler.data_min_[0]:.2f} veh/h  |  "
          f"max_train = {scaler.data_max_[0]:.2f} veh/h")
    print(f"  Signal normalisé → min={sensor_norm.min():.4f} | "
          f"max={sensor_norm.max():.4f}")

    return data_norm, scaler


def denormalize(values: np.ndarray, scaler: MinMaxScaler,
                sensor_idx: int = None) -> np.ndarray:
    """
    Dénormalise un vecteur avec le scaler du capteur.

    Fonctionne avec :
      - scaler mono-capteur (1 feature)  ← cas après la correction
      - scaler multi-capteurs (N features) ← ancien cas, rétrocompatible

    Paramètres
    ----------
    values     : np.ndarray shape (n,) ou (n,1)
    scaler     : MinMaxScaler utilisé lors de la normalisation
    sensor_idx : utile uniquement si le scaler est multi-features (ancien mode)

    Retour
    ------
    np.ndarray dénormalisé, shape (n,)
    """
    values = values.reshape(-1, 1)
    n_features = scaler.scale_.shape[0]

    if n_features == 1:
        # ── Nouveau mode : scaler mono-capteur ───────────────────────────────
        # inverse_transform directement sur (n, 1)
        return scaler.inverse_transform(values).ravel()
    else:
        # ── Ancien mode : scaler multi-capteurs (rétrocompatibilité) ─────────
        dummy = np.zeros((len(values), n_features))
        dummy[:, sensor_idx] = values[:, 0]
        return scaler.inverse_transform(dummy)[:, sensor_idx]


# ─────────────────────────────────────────────────────────────────────────────
# Ancienne fonction normalize_data — gardée pour rétrocompatibilité
# ─────────────────────────────────────────────────────────────────────────────

def normalize_data(data: np.ndarray) -> tuple:
    """
    Normalisation globale sur toutes les colonnes.
    ⚠ Dépréciée — utiliser normalize_single_sensor() à la place.
    """
    scaler    = MinMaxScaler(feature_range=(0, 1))
    data_norm = scaler.fit_transform(data)
    return data_norm, scaler


# ─────────────────────────────────────────────────────────────────────────────
# Features temporelles sin/cos
# ─────────────────────────────────────────────────────────────────────────────

def build_temporal_features(n_timestamps: int,
                             interval_minutes: int = 5) -> np.ndarray:
    """
    Génère 4 features temporelles cycliques pour chaque timestamp :
      • sin_hour, cos_hour  : encode l'heure de la journée (cycle 24h)
      • sin_day,  cos_day   : encode le jour de la semaine (cycle 7 jours)

    L'encodage sin/cos préserve la continuité circulaire :
      - 23h45 et 00h00 sont proches (sin/cos proches)
      - Dimanche et lundi sont proches

    Paramètres
    ----------
    n_timestamps     : nombre total de timestamps dans le dataset
    interval_minutes : intervalle entre mesures (5 min pour PEMS07)

    Retour
    ------
    features : np.ndarray, shape (n_timestamps, 4)
               colonnes : [sin_hour, cos_hour, sin_day, cos_day]
    """
    steps_per_day  = int(24 * 60 / interval_minutes)   # 288 pour 5 min
    steps_per_week = 7 * steps_per_day                  # 2016 pour 5 min

    t = np.arange(n_timestamps)

    # ── Encodage de l'heure ───────────────────────────────────────────────────
    hour_angle = 2 * np.pi * (t % steps_per_day) / steps_per_day
    sin_hour   = np.sin(hour_angle)
    cos_hour   = np.cos(hour_angle)

    # ── Encodage du jour de la semaine ────────────────────────────────────────
    day_angle = 2 * np.pi * (t % steps_per_week) / steps_per_week
    sin_day   = np.sin(day_angle)
    cos_day   = np.cos(day_angle)

    features = np.stack([sin_hour, cos_hour, sin_day, cos_day], axis=1)

    print(f"  Features temporelles : {features.shape} "
          f"[sin_hour, cos_hour, sin_day, cos_day]")
    return features.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Création des fenêtres glissantes multi-canaux
# ─────────────────────────────────────────────────────────────────────────────

def create_windows(data_norm: np.ndarray,
                   temporal_feats: np.ndarray,
                   sensor_idx: int = 0,
                   T_in: int = 288,
                   T_out: int = 1) -> tuple:
    """
    Construit des fenêtres glissantes avec 5 canaux d'entrée :
      Canal 0 : vitesse normalisée du capteur
      Canal 1 : sin(heure)
      Canal 2 : cos(heure)
      Canal 3 : sin(jour semaine)
      Canal 4 : cos(jour semaine)

    Paramètres
    ----------
    data_norm      : np.ndarray, shape (T, N) — vitesses (colonne capteur normalisée)
    temporal_feats : np.ndarray, shape (T, 4) — features temporelles
    sensor_idx     : index du capteur cible
    T_in           : longueur de la fenêtre d'entrée
    T_out          : horizon de prédiction

    Retour
    ------
    X : np.ndarray, shape (nb_samples, 5, T_in)
    y : np.ndarray, shape (nb_samples, T_out)
    """
    signal = data_norm[:, sensor_idx].astype(np.float32)  # (T,)

    combined = np.concatenate(
        [signal.reshape(-1, 1), temporal_feats], axis=1
    )  # shape : (T, 5)

    X, y = [], []
    for i in range(len(signal) - T_in - T_out + 1):
        X.append(combined[i : i + T_in, :].T)              # (5, T_in)
        y.append(signal[i + T_in : i + T_in + T_out])

    X = np.array(X, dtype=np.float32)   # (nb_samples, 5, T_in)
    y = np.array(y, dtype=np.float32)   # (nb_samples, T_out)

    print(f"  Fenêtres créées : X={X.shape}  "
          f"[canaux: vitesse | sin_h | cos_h | sin_d | cos_d]")
    print(f"                   y={y.shape}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# Split temporel  train / validation / test
# ─────────────────────────────────────────────────────────────────────────────

def temporal_split(X: np.ndarray, y: np.ndarray,
                   train_ratio: float = 0.7,
                   val_ratio: float = 0.1) -> dict:
    """
    Divise les données en train / validation / test dans l'ordre chronologique.
    ⚠ Aucun shuffle : le respect de l'ordre temporel est indispensable.
    """
    n       = len(X)
    i_train = int(n * train_ratio)
    i_val   = int(n * (train_ratio + val_ratio))

    splits = {
        "X_train": X[:i_train],      "y_train": y[:i_train],
        "X_val"  : X[i_train:i_val], "y_val"  : y[i_train:i_val],
        "X_test" : X[i_val:],        "y_test" : y[i_val:],
    }

    print(f"  Split → train={i_train} | val={i_val - i_train} "
          f"| test={n - i_val} échantillons")
    return splits