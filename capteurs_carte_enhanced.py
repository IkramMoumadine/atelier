"""
capteurs_carte_enhanced.py
==========================
Génère la carte interactive des capteurs PEMS07.
Les données sont lues depuis MongoDB Atlas (collection 'stations')
au lieu du fichier CSV.

Commande :
    python capteurs_carte_enhanced.py
"""

import pandas as pd
import folium
from geopy.distance import geodesic
from pymongo import MongoClient

# ── Connexion Atlas ───────────────────────────────────────────
MONGO_URI = "mongodb+srv://ikram:0EBDPyGLGdrO2nTy@traffic-cluster.prrlg7p.mongodb.net/?appName=traffic-cluster"
client    = MongoClient(MONGO_URI)
db        = client["traffic_pems07"]

# ── Lecture depuis MongoDB au lieu du CSV ─────────────────────
def load_stations_from_mongo():
    collection = db["stations"]
    records    = list(collection.find({}, {"_id": 0}))
    if not records:
        raise ValueError("❌ Aucun capteur trouvé dans MongoDB. Lance d'abord insert_stations.py")
    df = pd.DataFrame(records)
    print(f"✅ {len(df)} capteurs chargés depuis MongoDB Atlas")
    return df

# ─────────────────────────────────────────────
# CONFIGURATION COULEURS & PRIORITÉ
# ─────────────────────────────────────────────

FWY_COLORS = {}
ROUTE_PALETTE = [
    "#E63946", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0",
    "#00BCD4", "#F44336", "#8BC34A", "#FF5722", "#3F51B5",
    "#009688", "#FFC107", "#607D8B", "#E91E63", "#795548",
]

def get_fwy_color(fwy):
    if fwy not in FWY_COLORS:
        idx = len(FWY_COLORS) % len(ROUTE_PALETTE)
        FWY_COLORS[fwy] = ROUTE_PALETTE[idx]
    return FWY_COLORS[fwy]

def get_priority(row, data):
    fwy_counts = data['Fwy'].value_counts()
    top_fwys   = fwy_counts.head(3).index.tolist()
    if row['Fwy'] in top_fwys and row['Dir'] in ['N', 'S', 'NB', 'SB']:
        return "HIGH"
    elif row['Dir'] in ['E', 'W', 'EB', 'WB'] or row['Fwy'] in fwy_counts.head(6).index:
        return "MEDIUM"
    else:
        return "LOW"

PRIORITY_CONFIG = {
    "HIGH":   {"color": "#FF3333", "icon": "star",       "size": 12, "opacity": 1.0,  "label": "🔴 Priorité HAUTE"},
    "MEDIUM": {"color": "#FF9900", "icon": "info-sign",  "size": 8,  "opacity": 0.85, "label": "🟠 Priorité MOYENNE"},
    "LOW":    {"color": "#33BB33", "icon": "map-marker", "size": 6,  "opacity": 0.7,  "label": "🟢 Priorité BASSE"},
}

# ─────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # ── 1. Charger depuis MongoDB ─────────────────────────────
    data = load_stations_from_mongo()

    # ── 2. Créer la carte ─────────────────────────────────────
    lat_mean = data['Latitude'].mean()
    lon_mean = data['Longitude'].mean()

    m = folium.Map(location=[lat_mean, lon_mean], zoom_start=12, tiles=None)

    folium.TileLayer("CartoDB.DarkMatter", name="🌑 Dark (défaut)", show=True).add_to(m)
    folium.TileLayer("CartoDB.Positron",   name="⬜ Clair").add_to(m)
    folium.TileLayer("OpenStreetMap",      name="🗺️ OpenStreetMap").add_to(m)

    # ── 3. Groupes par priorité ───────────────────────────────
    priority_groups = {
        "HIGH":   folium.FeatureGroup(name="🔴 Capteurs Priorité HAUTE",   show=True),
        "MEDIUM": folium.FeatureGroup(name="🟠 Capteurs Priorité MOYENNE", show=True),
        "LOW":    folium.FeatureGroup(name="🟢 Capteurs Priorité BASSE",   show=True),
    }
    link_groups = {}

    # ── 4. Ajouter les capteurs ───────────────────────────────
    data['Priority'] = data.apply(lambda row: get_priority(row, data), axis=1)

    for idx, row in data.iterrows():
        priority  = row['Priority']
        cfg       = PRIORITY_CONFIG[priority]
        fwy_color = get_fwy_color(row['Fwy'])

        popup_html = f"""
        <div style="font-family:'Segoe UI',sans-serif; min-width:200px;">
          <h4 style="margin:0 0 8px; color:{fwy_color}; border-bottom:2px solid {fwy_color}; padding-bottom:4px;">
            📍 Capteur #{int(row['ID'])}
          </h4>
          <table style="width:100%; font-size:13px; border-collapse:collapse;">
            <tr><td style="padding:3px 6px; color:#888;">Source</td>
                <td style="padding:3px 6px; font-weight:bold; color:#2196F3;">🗄️ MongoDB Atlas</td></tr>
            <tr style="background:#f5f5f5;">
                <td style="padding:3px 6px; color:#888;">Autoroute</td>
                <td style="padding:3px 6px; font-weight:bold; color:{fwy_color};">Fwy {row['Fwy']}</td></tr>
            <tr><td style="padding:3px 6px; color:#888;">Direction</td>
                <td style="padding:3px 6px; font-weight:bold;">{row['Dir']}</td></tr>
            <tr style="background:#f5f5f5;">
                <td style="padding:3px 6px; color:#888;">Latitude</td>
                <td style="padding:3px 6px;">{row['Latitude']:.5f}</td></tr>
            <tr><td style="padding:3px 6px; color:#888;">Longitude</td>
                <td style="padding:3px 6px;">{row['Longitude']:.5f}</td></tr>
            <tr style="background:#f5f5f5;">
                <td style="padding:3px 6px; color:#888;">Priorité</td>
                <td style="padding:3px 6px;">
                  <span style="background:{cfg['color']}; color:white; padding:2px 8px;
                         border-radius:12px; font-size:11px; font-weight:bold;">
                    {priority}
                  </span>
                </td></tr>
          </table>
        </div>
        """

        folium.Marker(
            location=[row['Latitude'], row['Longitude']],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"Fwy {row['Fwy']} | Dir {row['Dir']} | {priority}",
            icon=folium.Icon(
                color="red"    if priority == "HIGH"   else
                      "orange" if priority == "MEDIUM" else "green",
                icon=cfg['icon'], prefix="glyphicon"
            )
        ).add_to(priority_groups[priority])

        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=cfg['size'], color=fwy_color,
            fill=True, fill_color=fwy_color,
            fill_opacity=0.4, weight=2, opacity=cfg['opacity'],
            tooltip=f"Fwy {row['Fwy']}"
        ).add_to(priority_groups[priority])

    # ── 5. Liaisons entre capteurs proches ────────────────────
    SEUIL_KM = 3.0
    fwy_list = data['Fwy'].unique()

    for fwy in fwy_list:
        link_groups[fwy] = folium.FeatureGroup(
            name=f"🔗 Liaisons Fwy {fwy}", show=True)

    for i, row1 in data.iterrows():
        for j, row2 in data.iterrows():
            if i >= j or row1['Fwy'] != row2['Fwy']:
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
                    color=fwy_color, weight=2.5, opacity=0.65,
                    tooltip=f"Fwy {row1['Fwy']} | {distance:.2f} km"
                ).add_to(link_groups[row1['Fwy']])

    # ── 6. Légende ────────────────────────────────────────────
    legend_fwy_items = "".join([
        f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;">'
        f'<span style="display:inline-block;width:18px;height:4px;background:{color};border-radius:2px;"></span>'
        f'<span style="font-size:12px;">Fwy {fwy}</span></div>'
        for fwy, color in sorted(FWY_COLORS.items())
    ])

    legend_html = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:9999;
        background:rgba(20,20,30,0.92); color:#eee; border-radius:12px;
        padding:16px 20px; box-shadow:0 4px 24px rgba(0,0,0,0.5);
        font-family:'Segoe UI',sans-serif; min-width:200px;
        border:1px solid rgba(255,255,255,0.08);">
      <div style="font-size:14px; font-weight:700; margin-bottom:10px; color:#fff;">
        📡 Légende Capteurs
      </div>
      <div style="font-size:10px; color:#2196F3; margin-bottom:8px;">
        🗄️ Source : MongoDB Atlas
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
      <div style="font-size:10px; color:#666;">Seuil liaison : {SEUIL_KM} km</div>
      <div style="font-size:10px; color:#666;">Total capteurs : {len(data)}</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # ── 7. Ajouter les groupes à la carte ─────────────────────
    for grp in priority_groups.values():
        grp.add_to(m)
    for grp in link_groups.values():
        grp.add_to(m)

    folium.LayerControl(collapsed=False, position="topright").add_to(m)

    # ── 8. Sauvegarder ───────────────────────────────────────
    m.save("capteurs_carte_enhanced.html")
    print("✅ Carte enregistrée → capteurs_carte_enhanced.html")
    print(f"   → {len(data)} capteurs | {len(fwy_list)} autoroutes")
    print(f"   → Source : MongoDB Atlas (collection 'stations')")
