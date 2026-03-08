# src/utils/travel_time.py

import numpy as np

def compute_travel_time(speeds, distances):
    """
    Calcule Travel Time = distance / vitesse pour chaque segment
    speeds : np.array (nb_samples, nb_segments)
    distances : np.array (nb_segments,)
    """
    tt = np.zeros(speeds.shape[0])
    for i in range(speeds.shape[0]):
        tt[i] = np.sum(distances / np.maximum(speeds[i], 1e-3))  # éviter division par 0
    return tt



def compute_travel_time_single_step(speeds, segment_lengths):
    """
    speeds : array shape (n_sensors,)
    segment_lengths : array shape (n_sensors,)
    
    Retourne le travel time total pour un pas de temps.
    """
    # éviter division par zéro
    speeds = np.clip(speeds, 1e-3, None)
    travel_time_segments = segment_lengths / speeds
    return np.sum(travel_time_segments)


def compute_travel_time_sequence(speeds_seq, segment_lengths):
    """
    speeds_seq : shape (n_samples, n_sensors)
    segment_lengths : shape (n_sensors,)
    
    Retourne travel time pour chaque échantillon
    """
    speeds_seq = np.clip(speeds_seq, 1e-3, None)
    tt = segment_lengths / speeds_seq
    return np.sum(tt, axis=1)


def compute_travel_time_route(speeds_seq, segment_lengths, route_indices):
    """
    speeds_seq : (n_samples, n_sensors)
    segment_lengths : (n_sensors,)
    route_indices : liste des capteurs formant le trajet
    
    Retourne travel time pour le trajet seulement
    """
    # sélectionner seulement les capteurs du trajet
    speeds_route = speeds_seq[:, route_indices]
    lengths_route = segment_lengths[route_indices]

    speeds_route = np.clip(speeds_route, 1e-3, None)

    tt = lengths_route / speeds_route
    return np.sum(tt, axis=1)