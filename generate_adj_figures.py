"""
generate_adj_figures.py
=======================
Génère les figures pour la section 2.4 — Matrice d'adjacence (GCN)

Fichiers requis :
  - data/PEMS07/PeMSD7_M_Station_Info.csv  (coordonnées GPS capteurs)
  - data/PEMS07/PEMS07.csv                 (arêtes : from, to, cost)

Figures produites :
  results/adj/fig2_4b_heatmap_adjacence.png
  results/adj/fig2_4c_distribution_degres.png
  results/adj/fig2_4d_distribution_poids.png
  results/adj/fig2_4e_graphe_gps.png       (scatter géographique statique)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.spatial.distance import cdist

os.makedirs('results/adj', exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Paramètres gaussiens — à ajuster si besoin
# ─────────────────────────────────────────────────────────────────────────────
SIGMA      = 1.0    # largeur de bande gaussienne (sur les coûts normalisés)
THRESHOLD  = 0.1    # seuil sous lequel le poids est mis à 0 (sparsité)
N_SENSORS  = 883

# ─────────────────────────────────────────────────────────────────────────────
# 1. Chargement des données
# ─────────────────────────────────────────────────────────────────────────────
print("Chargement des fichiers...")

stations = pd.read_csv("data/PEMS07/PeMSD7_M_Station_Info.csv", index_col=0)
edges    = pd.read_csv("data/PEMS07/PEMS07.csv")

print(f"  Capteurs : {len(stations)}")
print(f"  Arêtes   : {len(edges)}")
print(f"  Colonnes stations : {list(stations.columns)}")
print(f"  Colonnes edges    : {list(edges.columns)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Construction de la matrice d'adjacence via PEMS07.csv
#    A(i,j) = exp(-cost² / σ²)  si cost < seuil, 0 sinon
# ─────────────────────────────────────────────────────────────────────────────
print("\nConstruction de la matrice d'adjacence...")

A = np.zeros((N_SENSORS, N_SENSORS), dtype=np.float32)

# Normaliser les coûts pour σ
costs = edges["cost"].values
sigma = costs.std() if SIGMA is None else SIGMA

for _, row in edges.iterrows():
    i, j, c = int(row["from"]), int(row["to"]), float(row["cost"])
    if i < N_SENSORS and j < N_SENSORS:
        w = np.exp(-c**2 / sigma**2)
        if w >= THRESHOLD:
            A[i, j] = w
            A[j, i] = w  # symétrique

# Diagonale = 1 (self-loop standard GCN)
np.fill_diagonal(A, 1.0)

n_nonzero  = np.count_nonzero(A) - N_SENSORS  # hors diagonale
sparsity   = 1 - (n_nonzero / (N_SENSORS * (N_SENSORS - 1)))
degrees    = (A > 0).sum(axis=1) - 1           # degré hors self-loop
weights_nz = A[A > 0][A[A > 0] < 1.0]         # poids hors diagonale

print(f"  Arêtes non-nulles (hors diag) : {n_nonzero}")
print(f"  Sparsité                       : {sparsity*100:.2f}%")
print(f"  Degré moyen                    : {degrees.mean():.2f}")
print(f"  Degré max                      : {degrees.max()}")
print(f"  Poids min / max                : {weights_nz.min():.4f} / {weights_nz.max():.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2.4b — Heatmap de sparsité de la matrice d'adjacence
# ─────────────────────────────────────────────────────────────────────────────
print("\nFigure 2.4b — Heatmap matrice d'adjacence...")

fig, ax = plt.subplots(figsize=(9, 8))

# Masquer les zéros pour les afficher en blanc
A_masked = np.ma.masked_where(A == 0, A)
cmap = plt.cm.YlOrRd
cmap.set_bad(color='white')

im = ax.imshow(A_masked, cmap=cmap, aspect='auto',
               vmin=THRESHOLD, vmax=1.0, interpolation='nearest')

plt.colorbar(im, ax=ax, label='Poids gaussien $w_{ij}$', fraction=0.046, pad=0.04)

ax.set_title(f'Matrice d\'adjacence $A$ — {N_SENSORS} capteurs\n'
             f'Sparsité : {sparsity*100:.1f}% | Arêtes : {n_nonzero} | '
             f'Degré moyen : {degrees.mean():.1f}',
             fontsize=12, fontweight='bold')
ax.set_xlabel('Index capteur $j$', fontsize=11)
ax.set_ylabel('Index capteur $i$', fontsize=11)

# Annotations : blocs autoroutes si détectables
ax.text(0.98, 0.02,
        f'$A(i,j) = \\exp(-d²/\\sigma²)$\n'
        f'$\\sigma={SIGMA}$, seuil={THRESHOLD}',
        transform=ax.transAxes, ha='right', va='bottom',
        fontsize=9, color='gray',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

plt.tight_layout()
plt.savefig('results/adj/fig2_4b_heatmap_adjacence.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → results/adj/fig2_4b_heatmap_adjacence.png")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2.4c — Distribution des degrés des nœuds
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 2.4c — Distribution des degrés...")

fig, ax = plt.subplots(figsize=(8, 5))

max_deg = int(degrees.max())
bins    = np.arange(0, max_deg + 2) - 0.5
counts, _, patches = ax.hist(degrees, bins=bins, color='steelblue',
                              edgecolor='white', linewidth=0.5, rwidth=0.85)

# Colorier selon la fréquence
norm = mcolors.Normalize(vmin=0, vmax=counts.max())
cmap_deg = plt.cm.Blues
for count, patch in zip(counts, patches):
    patch.set_facecolor(cmap_deg(norm(count)))

ax.axvline(degrees.mean(), color='crimson', linestyle='--', linewidth=1.8,
           label=f'Degré moyen = {degrees.mean():.1f}')
ax.axvline(np.median(degrees), color='orange', linestyle=':', linewidth=1.8,
           label=f'Médiane = {np.median(degrees):.0f}')

ax.set_xlabel('Degré du nœud (nombre de voisins)', fontsize=12)
ax.set_ylabel('Nombre de capteurs', fontsize=12)
ax.set_title('Distribution des degrés — Graphe routier PEMS07\n'
             f'({N_SENSORS} capteurs, {n_nonzero} arêtes, '
             f'sparsité {sparsity*100:.1f}%)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.set_xlim(-0.5, max_deg + 1)

# Stats dans la figure
stats_text = (f'Min : {degrees.min()}\n'
              f'Max : {degrees.max()}\n'
              f'Écart-type : {degrees.std():.1f}')
ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
        ha='right', va='top', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8))

ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('results/adj/fig2_4c_distribution_degres.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → results/adj/fig2_4c_distribution_degres.png")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2.4d — Distribution des poids non-nuls
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 2.4d — Distribution des poids...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Gauche : histogramme des poids
axes[0].hist(weights_nz, bins=50, color='darkorange', edgecolor='white',
             linewidth=0.4, density=True)
axes[0].axvline(weights_nz.mean(), color='crimson', linestyle='--',
                linewidth=1.8, label=f'Moyenne = {weights_nz.mean():.3f}')
axes[0].set_xlabel('Poids $w_{ij}$', fontsize=12)
axes[0].set_ylabel('Densité', fontsize=12)
axes[0].set_title('Distribution des poids non-nuls\n'
                  f'(hors self-loops, n={len(weights_nz):,})', fontsize=11)
axes[0].legend(fontsize=10)
axes[0].grid(alpha=0.3)

# Droite : distribution des coûts bruts (distances)
raw_costs = edges["cost"].values
axes[1].hist(raw_costs, bins=50, color='steelblue', edgecolor='white',
             linewidth=0.4, density=True)
axes[1].axvline(raw_costs.mean(), color='crimson', linestyle='--',
                linewidth=1.8, label=f'Moyenne = {raw_costs.mean():.3f}')

# Courbe gaussienne pour visualiser l'effet du seuil
x_range = np.linspace(0, raw_costs.max(), 200)
gauss   = np.exp(-x_range**2 / SIGMA**2)
ax2_right = axes[1].twinx()
ax2_right.plot(x_range, gauss, 'r-', linewidth=2, alpha=0.7,
               label=f'$\\exp(-d²/{SIGMA}²)$')
ax2_right.axhline(THRESHOLD, color='green', linestyle=':', linewidth=1.5,
                  label=f'Seuil = {THRESHOLD}')
ax2_right.set_ylabel('Poids gaussien', fontsize=10, color='red')
ax2_right.legend(loc='upper right', fontsize=9)

axes[1].set_xlabel('Distance / coût $d_{ij}$', fontsize=12)
axes[1].set_ylabel('Densité', fontsize=12)
axes[1].set_title(f'Distribution des distances brutes\n'
                  f'+ fonction de pondération gaussienne ($\\sigma={SIGMA}$)',
                  fontsize=11)
axes[1].legend(loc='upper left', fontsize=10)
axes[1].grid(alpha=0.3)

fig.suptitle('Pondération gaussienne — Justification du choix de σ et du seuil',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('results/adj/fig2_4d_distribution_poids.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → results/adj/fig2_4d_distribution_poids.png")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2.4e — Graphe géographique (scatter GPS + arêtes)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 2.4e — Graphe géographique...")

# Couleurs par autoroute
fwy_list   = sorted(stations["Fwy"].unique())
palette    = plt.cm.tab10(np.linspace(0, 1, len(fwy_list)))
fwy_colors = {fwy: palette[i] for i, fwy in enumerate(fwy_list)}

fig, ax = plt.subplots(figsize=(11, 9))

# Tracer les arêtes (sous les nœuds)
ax.set_facecolor('#f8f8f8')
for _, row in edges.iterrows():
    i, j = int(row["from"]), int(row["to"])
    if i < len(stations) and j < len(stations):
        w = np.exp(-row["cost"]**2 / SIGMA**2)
        if w >= THRESHOLD:
            xi, yi = stations.iloc[i]["Longitude"], stations.iloc[i]["Latitude"]
            xj, yj = stations.iloc[j]["Longitude"], stations.iloc[j]["Latitude"]
            ax.plot([xi, xj], [yi, yj], '-', color='gray',
                    alpha=w * 0.6, linewidth=0.8)

# Tracer les capteurs colorés par autoroute
for fwy in fwy_list:
    subset = stations[stations["Fwy"] == fwy]
    ax.scatter(subset["Longitude"], subset["Latitude"],
               s=25, color=fwy_colors[fwy], zorder=3,
               label=f'Fwy {fwy}', edgecolors='white', linewidths=0.3)

ax.set_xlabel('Longitude', fontsize=11)
ax.set_ylabel('Latitude', fontsize=11)
ax.set_title(f'Graphe routier PEMS07 — {N_SENSORS} capteurs, {n_nonzero} arêtes\n'
             f'Arêtes pondérées par $\\exp(-d²/\\sigma²)$, seuil={THRESHOLD}',
             fontsize=12, fontweight='bold')

legend = ax.legend(title='Autoroute', fontsize=8, title_fontsize=9,
                   loc='upper left', ncol=2,
                   framealpha=0.9, edgecolor='gray')
ax.grid(alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig('results/adj/fig2_4e_graphe_gps.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → results/adj/fig2_4e_graphe_gps.png")

# ─────────────────────────────────────────────────────────────────────────────
# Résumé
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  RÉSUMÉ MATRICE D'ADJACENCE")
print("="*55)
print(f"  Taille         : {N_SENSORS} × {N_SENSORS}")
print(f"  Arêtes totales : {n_nonzero}")
print(f"  Sparsité       : {sparsity*100:.2f}%")
print(f"  Degré moyen    : {degrees.mean():.2f} ± {degrees.std():.2f}")
print(f"  Degré médian   : {np.median(degrees):.0f}")
print(f"  σ gaussien     : {SIGMA}")
print(f"  Seuil          : {THRESHOLD}")
print("="*55)
print("\n✅ Toutes les figures sauvegardées dans results/adj/")

# Sauvegarder la matrice pour le GCN
np.save('data/PEMS07/adj_matrix.npy', A)
print("✅ Matrice A sauvegardée → data/PEMS07/adj_matrix.npy")
