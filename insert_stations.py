"""
insert_stations.py
==================
Importe PeMSD7_M_Station_Info.csv dans MongoDB Atlas.
À exécuter UNE SEULE FOIS.

Commande :
    python insert_stations.py
"""

import pandas as pd
from pymongo import MongoClient

# ── Connexion Atlas ───────────────────────────────────────────
MONGO_URI = "mongodb+srv://ikram:0EBDPyGLGdrO2nTy@traffic-cluster.prrlg7p.mongodb.net/?appName=traffic-cluster"
client    = MongoClient(MONGO_URI)
db        = client["traffic_pems07"]

def insert_stations():
    # ── Lire le CSV ───────────────────────────────────────────
    df = pd.read_csv("data/PEMS07/PeMSD7_M_Station_Info.csv")
    print(f"✅ CSV chargé — {len(df)} capteurs | Colonnes : {list(df.columns)}")

    # ── Nettoyer la collection existante ─────────────────────
    collection = db["stations"]
    collection.drop()
    print("🗑️  Collection 'stations' réinitialisée")

    # ── Insérer tous les capteurs ─────────────────────────────
    records = df.to_dict(orient="records")
    collection.insert_many(records)
    print(f"✅ {len(records)} capteurs insérés dans MongoDB Atlas")

    # ── Créer un index sur ID pour recherche rapide ───────────
    collection.create_index("ID")
    print("📌 Index créé sur le champ 'ID'")

    # ── Aperçu des données insérées ───────────────────────────
    print("\nAperçu des 3 premiers capteurs :")
    for doc in collection.find({}, {"_id": 0}).limit(3):
        print(f"  {doc}")

if __name__ == "__main__":
    try:
        client.admin.command('ping')
        print("✅ Connexion MongoDB Atlas réussie !\n")
        insert_stations()
    except Exception as e:
        print(f"❌ Erreur : {e}")
