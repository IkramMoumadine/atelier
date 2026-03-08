import pandas as pd
import folium
from folium.plugins import MarkerCluster, GroupedLayerControl
from geopy.distance import geodesic
import random
import colorsys

# --- Étape 1 : Lire le fichier CSV des capteurs ---
data = pd.read_csv("data/PEMS07/PeMSD7_M_Station_Info.csv")

# ─────────────────────────────────────────────
# CONFIGURATION COULEURS & PRIORITÉ
# ─────────────────────────────────────────────

# Palette de couleurs distinctes pour chaque autoroute (Fwy)
FWY_COLORS = {}
ROUTE_PALETTE = [
    "#E63946",  # rouge vif
    "#2196F3",  # bleu
    "#4CAF50",  # vert
    "#FF9800",  # orange
    "#9C27B0",  # violet
    "#00BCD4",  # cyan
    "#F44336",  # rouge
    "#8BC34A",  # vert clair
    "#FF5722",  # orange profond
    "#3F51B5",  # indigo
    "#009688",  # teal
    "#FFC107",  # ambre
    "#607D8B",  # bleu-gris
    "#E91E63",  # rose
    "#795548",  # marron
]

def get_fwy_color(fwy):
    """Retourne une couleur fixe par autoroute."""
    if fwy not in FWY_COLORS:
        idx = len(FWY_COLORS) % len(ROUTE_PALETTE)
        FWY_COLORS[fwy] = ROUTE_PALETTE[idx]
    return FWY_COLORS[fwy]

def get_priority(row, data):
    """
    Calcule la priorité d'un capteur :
    HIGH   → Autoroutes principales (Fwy les plus fréquentes) + direction NB/SB
    MEDIUM → Directions EB/WB ou autoroutes secondaires
    LOW    → Autoroutes rares ou données incomplètes
    """
    fwy_counts = data['Fwy'].value_counts()
    top_fwys = fwy_counts.head(3).index.tolist()

    if row['Fwy'] in top_fwys and row['Dir'] in ['N', 'S', 'NB', 'SB']:
        return "HIGH"
    elif row['Dir'] in ['E', 'W', 'EB', 'WB'] or row['Fwy'] in fwy_counts.head(6).index:
        return "MEDIUM"
    else:
        return "LOW"

PRIORITY_CONFIG = {
    "HIGH":   {"color": "#FF3333", "icon": "star",        "size": 12, "opacity": 1.0,  "label": "🔴 Priorité HAUTE"},
    "MEDIUM": {"color": "#FF9900", "icon": "info-sign",   "size": 8,  "opacity": 0.85, "label": "🟠 Priorité MOYENNE"},
    "LOW":    {"color": "#33BB33", "icon": "map-marker",  "size": 6,  "opacity": 0.7,  "label": "🟢 Priorité BASSE"},
}

# ─────────────────────────────────────────────
# CRÉATION DE LA CARTE
# ─────────────────────────────────────────────

lat_mean = data['Latitude'].mean()
lon_mean = data['Longitude'].mean()

m = folium.Map(
    location=[lat_mean, lon_mean],
    zoom_start=12,
    tiles=None
)

# Fonds de carte au choix
folium.TileLayer("CartoDB.DarkMatter",   name="🌑 Dark (défaut)", show=True).add_to(m)
folium.TileLayer("CartoDB.Positron",     name="⬜ Clair").add_to(m)
folium.TileLayer("OpenStreetMap",        name="🗺️ OpenStreetMap").add_to(m)

# ─────────────────────────────────────────────
# GROUPES DE FEATURES PAR PRIORITÉ
# ─────────────────────────────────────────────

priority_groups = {
    "HIGH":   folium.FeatureGroup(name="🔴 Capteurs Priorité HAUTE",   show=True),
    "MEDIUM": folium.FeatureGroup(name="🟠 Capteurs Priorité MOYENNE", show=True),
    "LOW":    folium.FeatureGroup(name="🟢 Capteurs Priorité BASSE",   show=True),
}

# Groupe pour les liaisons par autoroute
link_groups = {}

# ─────────────────────────────────────────────
# AJOUT DES CAPTEURS
# ─────────────────────────────────────────────

data['Priority'] = data.apply(lambda row: get_priority(row, data), axis=1)

for idx, row in data.iterrows():
    priority   = row['Priority']
    cfg        = PRIORITY_CONFIG[priority]
    fwy_color  = get_fwy_color(row['Fwy'])

    # Popup enrichi
    popup_html = f"""
    <div style="font-family: 'Segoe UI', sans-serif; min-width:200px;">
      <h4 style="margin:0 0 8px; color:{fwy_color}; border-bottom:2px solid {fwy_color}; padding-bottom:4px;">
        📍 Capteur #{int(row['ID'])}
      </h4>
      <table style="width:100%; font-size:13px; border-collapse:collapse;">
        <tr><td style="padding:3px 6px; color:#888;">Autoroute</td>
            <td style="padding:3px 6px; font-weight:bold; color:{fwy_color};">Fwy {row['Fwy']}</td></tr>
        <tr style="background:#f5f5f5;">
            <td style="padding:3px 6px; color:#888;">Direction</td>
            <td style="padding:3px 6px; font-weight:bold;">{row['Dir']}</td></tr>
        <tr><td style="padding:3px 6px; color:#888;">Latitude</td>
            <td style="padding:3px 6px;">{row['Latitude']:.5f}</td></tr>
        <tr style="background:#f5f5f5;">
            <td style="padding:3px 6px; color:#888;">Longitude</td>
            <td style="padding:3px 6px;">{row['Longitude']:.5f}</td></tr>
        <tr><td style="padding:3px 6px; color:#888;">Priorité</td>
            <td style="padding:3px 6px;">
              <span style="background:{cfg['color']}; color:white; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:bold;">
                {priority}
              </span>
            </td></tr>
      </table>
    </div>
    """

    # Marqueur avec cercle coloré par Fwy + icône par priorité
    folium.Marker(
        location=[row['Latitude'], row['Longitude']],
        popup=folium.Popup(popup_html, max_width=260),
        tooltip=f"Fwy {row['Fwy']} | Dir {row['Dir']} | {priority}",
        icon=folium.Icon(
            color="red"    if priority == "HIGH"   else
                  "orange" if priority == "MEDIUM" else "green",
            icon=cfg['icon'],
            prefix="glyphicon"
        )
    ).add_to(priority_groups[priority])

    # Cercle de fond coloré par autoroute
    folium.CircleMarker(
        location=[row['Latitude'], row['Longitude']],
        radius=cfg['size'],
        color=fwy_color,
        fill=True,
        fill_color=fwy_color,
        fill_opacity=0.4,
        weight=2,
        opacity=cfg['opacity'],
        tooltip=f"Fwy {row['Fwy']}"
    ).add_to(priority_groups[priority])

# ─────────────────────────────────────────────
# LIAISONS ENTRE CAPTEURS PROCHES (par Fwy)
# ─────────────────────────────────────────────

SEUIL_KM = 3.0

fwy_list = data['Fwy'].unique()
for fwy in fwy_list:
    grp_name = f"🔗 Liaisons Fwy {fwy}"
    link_groups[fwy] = folium.FeatureGroup(name=grp_name, show=True)

for i, row1 in data.iterrows():
    for j, row2 in data.iterrows():
        if i >= j:
            continue
        # On ne lie que les capteurs de la même autoroute
        if row1['Fwy'] != row2['Fwy']:
            continue
        distance = geodesic(
            (row1['Latitude'], row1['Longitude']),
            (row2['Latitude'], row2['Longitude'])
        ).km
        if distance <= SEUIL_KM:
            fwy_color = get_fwy_color(row1['Fwy'])
            folium.PolyLine(
                locations=[
                    (row1['Latitude'], row1['Longitude']),
                    (row2['Latitude'], row2['Longitude'])
                ],
                color=fwy_color,
                weight=2.5,
                opacity=0.65,
                tooltip=f"Fwy {row1['Fwy']} | {distance:.2f} km"
            ).add_to(link_groups[row1['Fwy']])

# ─────────────────────────────────────────────
# LÉGENDE HTML PERSONNALISÉE
# ─────────────────────────────────────────────

legend_fwy_items = "".join([
    f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;">'
    f'<span style="display:inline-block;width:18px;height:4px;background:{color};border-radius:2px;"></span>'
    f'<span style="font-size:12px;">Fwy {fwy}</span></div>'
    for fwy, color in sorted(FWY_COLORS.items())
])

legend_html = f"""
<div id="legend" style="
    position: fixed; bottom: 30px; left: 30px; z-index: 9999;
    background: rgba(20,20,30,0.92); color: #eee;
    border-radius: 12px; padding: 16px 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5);
    font-family: 'Segoe UI', sans-serif;
    min-width: 200px; backdrop-filter: blur(6px);
    border: 1px solid rgba(255,255,255,0.08);
">
  <div style="font-size:14px; font-weight:700; margin-bottom:10px; letter-spacing:.5px; color:#fff;">
    📡 Légende Capteurs
  </div>

  <div style="font-size:11px; text-transform:uppercase; letter-spacing:1px; color:#aaa; margin-bottom:6px;">Priorité</div>
  <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
    <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#FF3333;"></span>
    <span style="font-size:12px;">HAUTE</span>
  </div>
  <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
    <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#FF9900;"></span>
    <span style="font-size:12px;">MOYENNE</span>
  </div>
  <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
    <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#33BB33;"></span>
    <span style="font-size:12px;">BASSE</span>
  </div>

  <hr style="border:none;border-top:1px solid rgba(255,255,255,0.1);margin:10px 0;">

  <div style="font-size:11px; text-transform:uppercase; letter-spacing:1px; color:#aaa; margin-bottom:6px;">Autoroutes</div>
  {legend_fwy_items}

  <hr style="border:none;border-top:1px solid rgba(255,255,255,0.1);margin:10px 0;">
  <div style="font-size:10px; color:#666;">Seuil liaison: {SEUIL_KM} km</div>
  <div style="font-size:10px; color:#666;">Total capteurs: {len(data)}</div>
</div>
"""

m.get_root().html.add_child(folium.Element(legend_html))

# ─────────────────────────────────────────────
# AJOUT DES GROUPES À LA CARTE
# ─────────────────────────────────────────────

for grp in priority_groups.values():
    grp.add_to(m)

for grp in link_groups.values():
    grp.add_to(m)

# Contrôle des couches
folium.LayerControl(collapsed=False, position="topright").add_to(m)

# ─────────────────────────────────────────────
# SAUVEGARDE
# ─────────────────────────────────────────────

m.save("capteurs_carte_enhanced.html")
print("✅ Carte enregistrée dans capteurs_carte_enhanced.html")
print(f"   → {len(data)} capteurs | {len(fwy_list)} autoroutes détectées")
print(f"   → Couleurs attribuées : {dict(sorted(FWY_COLORS.items()))}")