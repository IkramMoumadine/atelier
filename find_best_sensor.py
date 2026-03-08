"""
tools/find_best_sensor.py
=========================
Utilitaire pour identifier les capteurs avec les patterns
temporels les plus exploitables pour la prédiction.

Usage :
    python tools/find_best_sensor.py

Critères analysés :
    1. Range journalier moyen  — amplitude du cycle jour/nuit
    2. Autocorrélation à 288   — répétabilité d'un jour à l'autre
    3. SNR (rapport signal/bruit) — signal structuré vs bruit
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.load_data import load_pems07

# ─────────────────────────────────────────────────────────────────────────────
# Chargement
# ─────────────────────────────────────────────────────────────────────────────
data = np.load("data/PEMS07/data.npy")[:, :, 0]
n_timestamps, n_sensors = data.shape
steps_per_day = 288
n_days = n_timestamps // steps_per_day

print(f"Dataset : {n_timestamps} timesteps | {n_sensors} capteurs | {n_days} jours")

# ─────────────────────────────────────────────────────────────────────────────
# Critère 1 — Range journalier moyen (amplitude cycle jour/nuit)
# ─────────────────────────────────────────────────────────────────────────────
daily_ranges = []
for s in range(n_sensors):
    ranges = []
    for d in range(n_days):
        day = data[d*steps_per_day:(d+1)*steps_per_day, s]
        ranges.append(day.max() - day.min())
    daily_ranges.append(np.mean(ranges))
daily_ranges = np.array(daily_ranges)

# ─────────────────────────────────────────────────────────────────────────────
# Critère 2 — Autocorrélation à lag=288 (répétabilité jour à jour)
# ─────────────────────────────────────────────────────────────────────────────
autocorr_288 = []
for s in range(n_sensors):
    sig = data[:, s]
    if len(sig) > steps_per_day:
        x = sig[:-steps_per_day]
        y = sig[steps_per_day:]
        corr = np.corrcoef(x, y)[0, 1]
        autocorr_288.append(corr if not np.isnan(corr) else 0)
    else:
        autocorr_288.append(0)
autocorr_288 = np.array(autocorr_288)

# ─────────────────────────────────────────────────────────────────────────────
# Score combiné
# ─────────────────────────────────────────────────────────────────────────────
# Normaliser chaque critère entre 0 et 1
range_norm = (daily_ranges - daily_ranges.min()) / (daily_ranges.max() - daily_ranges.min() + 1e-8)
autocorr_norm = (autocorr_288 - autocorr_288.min()) / (autocorr_288.max() - autocorr_288.min() + 1e-8)

# Score final : 50% range + 50% autocorrélation
score = 0.5 * range_norm + 0.5 * autocorr_norm

top10_idx = np.argsort(score)[-10:][::-1]

# ─────────────────────────────────────────────────────────────────────────────
# Affichage résultats
# ─────────────────────────────────────────────────────────────────────────────
print("\nTop 10 capteurs recommandés pour la prédiction :")
print(f"  {'Rang':<5} {'Capteur':<10} {'Range/jour':<14} {'Autocorr(288)':<16} {'Score'}")
print(f"  {'─'*55}")
for rank, idx in enumerate(top10_idx, 1):
    print(f"  {rank:<5} {idx:<10} {daily_ranges[idx]:<14.4f} "
          f"{autocorr_288[idx]:<16.4f} {score[idx]:.4f}")

best = top10_idx[0]
print(f"\n→ Capteur recommandé : {best}")
print(f"  Mets SENSOR_IDX = {best} dans main.py")

# ─────────────────────────────────────────────────────────────────────────────
# Visualisation signal du meilleur capteur sur 3 jours
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
colors = ["#2196F3", "#FF5722", "#4CAF50"]

for day in range(min(3, n_days)):
    start = day * steps_per_day
    end   = (day + 1) * steps_per_day
    x     = np.linspace(0, 24, steps_per_day)
    axes[0].plot(x, data[start:end, best],
                 color=colors[day], label=f"Jour {day+1}", linewidth=1.2)

axes[0].set_title(f"Meilleur capteur ({best}) — évolution sur 3 jours "
                  f"| Score={score[best]:.3f}", fontweight='bold')
axes[0].set_xlabel("Heure de la journée")
axes[0].set_ylabel("Valeur")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Scores de tous les capteurs
axes[1].bar(range(n_sensors), score, color='steelblue', alpha=0.7, width=1.0)
axes[1].scatter(top10_idx, score[top10_idx], color='tomato', zorder=5, s=60,
                label='Top 10')
for idx in top10_idx[:3]:
    axes[1].annotate(f'#{idx}', xy=(idx, score[idx]),
                     xytext=(0, 4), textcoords='offset points',
                     ha='center', fontsize=8, fontweight='bold', color='tomato')
axes[1].set_title("Score de prédictibilité par capteur")
axes[1].set_xlabel("Index capteur")
axes[1].set_ylabel("Score")
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/best_sensors.png', dpi=150, bbox_inches='tight')
print("\nFigure sauvegardée → results/best_sensors.png")
plt.show()