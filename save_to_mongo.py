from pymongo import MongoClient
from datetime import datetime

# ── Connexion Atlas ───────────────────────────────────────────
MONGO_URI = "mongodb+srv://ikram:0EBDPyGLGdrO2nTy@traffic-cluster.prrlg7p.mongodb.net/?appName=traffic-cluster"

client = MongoClient(MONGO_URI)
db     = client["traffic_pems07"]


# ── Sauvegarder les métriques d'un modèle ────────────────────
def save_metrics(model_name, metrics, config):
    collection = db["resultats"]
    doc = {
        "modele"   : model_name,
        "date"     : datetime.now(),
        "config"   : {
            "T_in"       : config.seq_length,
            "horizon"    : config.pred_length,
            "num_nodes"  : config.num_nodes,
            "epochs"     : config.epochs,
            "hidden_dim" : getattr(config, "hidden_dim", None),
        },
        "metriques": {
            "MAE"  : round(float(metrics.get("MAE",  0)), 4),
            "RMSE" : round(float(metrics.get("RMSE", 0)), 4),
            "MAPE" : round(float(metrics.get("MAPE", 0)), 4),
            "R2"   : round(float(metrics.get("R2",   0)), 4),
            "F1"   : round(float(metrics.get("F1",   0)), 4),
        }
    }
    collection.insert_one(doc)
    print(f"✅ [{model_name}] sauvegardé — RMSE={doc['metriques']['RMSE']} | MAE={doc['metriques']['MAE']} | MAPE={doc['metriques']['MAPE']}%")


# ── Afficher tous les résultats ───────────────────────────────
def get_all_results():
    collection = db["resultats"]
    results    = list(collection.find({}, {"_id": 0}).sort("date", -1))

    if not results:
        print("Aucun résultat trouvé dans MongoDB.")
        return []

    print("\n" + "="*70)
    print(f"  {'Modèle':<18} {'RMSE':>8} {'MAE':>8} {'MAPE':>8} {'R²':>8} {'F1':>8}")
    print("─"*70)
    for r in results:
        m = r["metriques"]
        print(f"  {r['modele']:<18} "
              f"{m.get('RMSE', 0):>8.2f} "
              f"{m.get('MAE',  0):>8.2f} "
              f"{m.get('MAPE', 0):>8.2f}% "
              f"{m.get('R2',   0):>8.4f} "
              f"{m.get('F1',   0):>8.4f}")
    print("="*70 + "\n")
    return results


# ── Test de connexion ─────────────────────────────────────────
if __name__ == "__main__":
    try:
        client.admin.command('ping')
        print("✅ Connexion MongoDB Atlas réussie !")
        get_all_results()
    except Exception as e:
        print(f"❌ Erreur de connexion : {e}")