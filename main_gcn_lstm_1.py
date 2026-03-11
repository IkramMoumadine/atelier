# main_gcn_lstm.py — GCN + LSTM
# Config unifiée — figures sauvegardées dans results/gcn_lstm/

import os
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ═══════════════════════════════════════════════════════════
# CONFIG — unifiée
# ═══════════════════════════════════════════════════════════
class Config:
    def __init__(self):
        self.file_path      = r"data/PEMS07"
        self.adjacency_file = os.path.join(self.file_path, "PEMS07.csv")
        self.signal_file    = os.path.join(self.file_path, "PEMS07_signal.npz")  # ✅ nom original
        self.num_nodes      = 50
        self.seq_length     = 12           # ✅ T_in = 12
        self.pred_length    = 1            # ✅ horizon = 5 min
        self.batch_size     = 64           # ✅ identique
        self.epochs         = 50           # ✅ uniformisé
        self.learning_rate  = 1e-3         # ✅ identique
        self.hidden_dim     = 64
        self.seed           = 42           # ✅ reproductibilité
        self.out_dir        = "results/gcn_lstm1_1"
        self.device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ═══════════════════════════════════════════════════════════
# DATA LOADER
# ═══════════════════════════════════════════════════════════
class TrafficDataLoader:
    def __init__(self, config):
        self.config = config
        self._min   = None
        self._max   = None

    def load_traffic_data(self):
        data      = np.load(self.config.signal_file)
        data      = np.load(self.config.signal_file, allow_pickle=True)
        full_data = data['data'] if hasattr(data, 'files') else np.array(data)                        # ✅ clé originale

        required_nodes = [13, 537, 864]
        other_nodes    = [n for n in range(883)
                          if n not in required_nodes
                          ][:self.config.num_nodes - len(required_nodes)]
        self.selected_nodes = required_nodes + other_nodes
        self.node_local_idx = {orig: loc
                               for loc, orig in enumerate(self.selected_nodes)}
        return full_data[:, self.selected_nodes, :]

    def load_adjacency_matrix(self):
        df          = pd.read_csv(self.config.adjacency_file)
        sel         = self.selected_nodes
        orig_to_loc = {orig: loc for loc, orig in enumerate(sel)}
        n           = len(sel)
        adj         = np.zeros((n, n))
        dist        = np.zeros((n, n))
        for _, row in df.iterrows():
            i, j, d = int(row['from']), int(row['to']), float(row['cost'])
            if i in orig_to_loc and j in orig_to_loc:
                li, lj = orig_to_loc[i], orig_to_loc[j]
                adj[li, lj] = adj[lj, li] = 1
                dist[li, lj] = dist[lj, li] = d
        return adj, dist

    def prepare_sequences(self, data):
        S, P = self.config.seq_length, self.config.pred_length
        seqs, tgts = [], []
        for i in range(len(data) - S - P + 1):
            seqs.append(data[i:i+S,     :, 0:1])
            tgts.append(data[i+S:i+S+P, :, 0:1])
        return np.array(seqs), np.array(tgts)

    def create_data_loaders(self):
        traffic_data  = self.load_traffic_data()
        adj_matrix, _ = self.load_adjacency_matrix()

        self._max = traffic_data.max(axis=(0, 1), keepdims=True)
        self._min = traffic_data.min(axis=(0, 1), keepdims=True)
        norm_data = 2. * (traffic_data - self._min) / (self._max - self._min + 1e-8) - 1.

        X, y = self.prepare_sequences(norm_data)

        # ✅ Split 70/10/20
        n         = len(X)
        train_end = int(0.7 * n)
        val_end   = int(0.8 * n)

        def make_loader(Xd, yd, shuffle):
            ds = TensorDataset(torch.FloatTensor(Xd), torch.FloatTensor(yd))
            return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

        print(f"\n{'='*50}")
        print(f"  Train: {train_end} | Val: {val_end-train_end} | Test: {n-val_end}")
        print(f"{'='*50}\n")

        return (make_loader(X[:train_end],        y[:train_end],        True),
                make_loader(X[train_end:val_end], y[train_end:val_end], False),
                make_loader(X[val_end:],          y[val_end:],          False),
                adj_matrix,
                traffic_data)

# ═══════════════════════════════════════════════════════════
# MODÈLE GCN + LSTM
# ═══════════════════════════════════════════════════════════
class GCN_LSTM(nn.Module):
    def __init__(self, num_nodes, input_dim, hidden_dim, output_dim, adj_matrix):
        super().__init__()
        self.num_nodes  = num_nodes
        self.hidden_dim = hidden_dim

        adj_norm = self._normalize_adj(adj_matrix)
        self.register_buffer('adj', torch.FloatTensor(adj_norm))

        self.gcn1    = nn.Linear(input_dim,  hidden_dim)
        self.gcn2    = nn.Linear(hidden_dim, hidden_dim)
        self.bn_gcn1 = nn.BatchNorm1d(num_nodes)
        self.bn_gcn2 = nn.BatchNorm1d(num_nodes)
        self.lstm    = nn.LSTM(hidden_dim, hidden_dim,
                               num_layers=2, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        self.fc      = nn.Linear(hidden_dim, output_dim)

    @staticmethod
    def _normalize_adj(adj):
        adj        = adj + np.eye(adj.shape[0])
        d          = np.sum(adj, axis=1)
        d_inv_sqrt = np.power(d, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        D          = np.diag(d_inv_sqrt)
        return D @ adj @ D

    def forward(self, x):
        B, S, N, _ = x.shape
        x_flat = x.reshape(B * S, N, -1)
        ax = torch.einsum('nm,bmf->bnf', self.adj, x_flat)
        h  = torch.relu(self.bn_gcn1(self.gcn1(ax)))
        ah = torch.einsum('nm,bmh->bnh', self.adj, h)
        h  = torch.relu(self.bn_gcn2(self.gcn2(ah)))
        h  = h.reshape(B, S, N, self.hidden_dim).permute(0, 2, 1, 3).reshape(B * N, S, self.hidden_dim)
        lstm_out, _ = self.lstm(h)
        h_last = lstm_out[:, -1, :]
        out = self.fc(self.dropout(h_last))
        return out.reshape(B, N, -1)

# ═══════════════════════════════════════════════════════════
# ENTRAÎNEMENT
# ═══════════════════════════════════════════════════════════
def train_model(config, train_loader, val_loader, adj_matrix):
    model = GCN_LSTM(
        num_nodes  = config.num_nodes,
        input_dim  = 1,
        hidden_dim = config.hidden_dim,
        output_dim = config.pred_length,
        adj_matrix = adj_matrix
    ).to(config.device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"GCN+LSTM | hidden={config.hidden_dim} | params={n_params:,} | device={config.device}\n")

    criterion  = nn.MSELoss()
    optimizer  = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    train_losses, val_losses = [], []
    best_val   = float('inf')
    best_state = None

    for epoch in range(config.epochs):
        model.train()
        t_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(config.device), by.to(config.device)
            optimizer.zero_grad()
            out = model(bx)
            if by.dim() == 4: by = by.squeeze(-1)
            by  = by.permute(0, 2, 1)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            t_loss += loss.item()

        avg_t = t_loss / len(train_loader)
        train_losses.append(avg_t)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(config.device), by.to(config.device)
                out = model(bx)
                if by.dim() == 4: by = by.squeeze(-1)
                by  = by.permute(0, 2, 1)
                v_loss += criterion(out, by).item()

        avg_v = v_loss / len(val_loader)
        val_losses.append(avg_v)
        scheduler.step(avg_v)

        if avg_v < best_val:
            best_val   = avg_v
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"  Epoch {epoch+1:02d}/{config.epochs} "
              f"| Train: {avg_t:.6f} | Val: {avg_v:.6f}")

    model.load_state_dict(best_state)
    os.makedirs(config.out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config.out_dir, "best_model.pt"))
    print(f"\n✅ Modèle sauvegardé → {config.out_dir}/best_model.pt")
    return model, train_losses, val_losses

# ═══════════════════════════════════════════════════════════
# PRÉDICTION & MÉTRIQUES
# ═══════════════════════════════════════════════════════════
def predict(model, test_loader, device):
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            out = model(bx.to(device))
            preds.append(out[:, :, 0:1].cpu().numpy())
            if by.dim() == 4: by = by.squeeze(-1)
            by = by.permute(0, 2, 1)
            truths.append(by[:, :, 0:1].cpu().numpy())
    return np.concatenate(preds, axis=0), np.concatenate(truths, axis=0)

def denorm(x, _min, _max):
    return (x + 1.) / 2. * (_max - _min) + _min

def compute_metrics(p, t):
    mae  = mean_absolute_error(t.flatten(), p.flatten())
    rmse = np.sqrt(mean_squared_error(t.flatten(), p.flatten()))
    mask = t.flatten() != 0
    mape = np.mean(np.abs((t.flatten()[mask] - p.flatten()[mask])
                          / t.flatten()[mask])) * 100
    ss_res = np.sum((t.flatten() - p.flatten()) ** 2)
    ss_tot = np.sum((t.flatten() - t.mean()) ** 2)
    r2     = 1 - ss_res / ss_tot
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

# ═══════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    config = Config()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    os.makedirs(config.out_dir, exist_ok=True)

    # ── 1. Données ────────────────────────────────────────
    loader = TrafficDataLoader(config)
    train_loader, val_loader, test_loader, adj_matrix, traffic_data = \
        loader.create_data_loaders()

    # ── 2. Entraînement ───────────────────────────────────
    model, train_losses, val_losses = train_model(
        config, train_loader, val_loader, adj_matrix)

    # ── 3. Prédictions & métriques ────────────────────────
    preds_norm, truths_norm = predict(model, test_loader, config.device)

    _min = loader._min
    _max = loader._max
    preds_r  = denorm(preds_norm,  _min, _max)
    truths_r = denorm(truths_norm, _min, _max)

    idx13 = loader.node_local_idx[13]
    p13   = preds_r[:,  idx13, 0]
    t13   = truths_r[:, idx13, 0]
    res13 = t13 - p13

    metrics = compute_metrics(preds_r, truths_r)
    m13     = compute_metrics(p13.reshape(-1,1), t13.reshape(-1,1))

    print(f"\n{'='*50}")
    print(f"  MÉTRIQUES GCN+LSTM — tous nœuds")
    print(f"{'='*50}")
    print(f"  MAE  : {metrics['MAE']:.4f} veh/h")
    print(f"  RMSE : {metrics['RMSE']:.4f} veh/h")
    print(f"  MAPE : {metrics['MAPE']:.2f} %")
    print(f"  R²   : {metrics['R2']:.4f}")
    print(f"{'='*50}\n")

    OUT = config.out_dir

    # ── Fig 1 : Courbe de loss ────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ep = range(1, len(train_losses)+1)
    ax.plot(ep, train_losses, label="Train Loss", color="#2196F3", linewidth=2)
    ax.plot(ep, val_losses,   label="Val Loss",   color="#F44336", linewidth=2, linestyle="--")
    best_ep = int(np.argmin(val_losses)) + 1
    ax.axvline(best_ep, color="green", linestyle=":", linewidth=1.5,
               label=f"Best epoch={best_ep}")
    ax.set_title("Courbe de Loss — GCN+LSTM")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_loss.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 01_loss.png")

    # ── Fig 2 : Prédictions capteur 13 ───────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    N = min(576, len(t13))
    ax.plot(t13[:N], label="Réel",   color="black",  linewidth=1.2)
    ax.plot(p13[:N], label="Prédit", color="#2196F3", linewidth=1.2)
    ax.set_title("GCN+LSTM — Prédictions capteur 13 (dénormalisé)")
    ax.set_xlabel("Pas de temps"); ax.set_ylabel("Débit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 02_predictions.png")

    # ── Fig 3 : Zoom 200 points ───────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4))
    N = min(200, len(t13))
    ax.plot(t13[:N], label="Réel",   color="black",  linewidth=1.5)
    ax.plot(p13[:N], label="Prédit", color="#F44336", linewidth=1.5, linestyle="--")
    ax.set_title("GCN+LSTM — Zoom 200 points (capteur 13)")
    ax.set_xlabel("Pas de temps"); ax.set_ylabel("Débit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_prediction_zoom.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 03_prediction_zoom.png")

    # ── Fig 4 : Scatter ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(t13, p13, alpha=0.3, s=5, color="#2196F3")
    mn, mx = t13.min(), t13.max()
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Parfait")
    ax.set_title(f"Scatter Réel vs Prédit — GCN+LSTM (R²={m13['R2']:.4f})")
    ax.set_xlabel("Réel (veh/h)"); ax.set_ylabel("Prédit (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/04_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 04_scatter.png")

    # ── Fig 5 : Résidus dans le temps ────────────────────
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(res13, color="#9C27B0", linewidth=0.8, alpha=0.7)
    ax.axhline(0,            color="black", linewidth=1.0, linestyle="--")
    ax.axhline(res13.mean(), color="red",   linewidth=1.2, linestyle="--",
               label=f"μ={res13.mean():.2f} veh/h")
    ax.set_title(f"Résidus GCN+LSTM — capteur 13 (σ={res13.std():.2f} veh/h)")
    ax.set_xlabel("Pas de temps"); ax.set_ylabel("Erreur (veh/h)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/05_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 05_residuals.png")

    # ── Fig 6 : Distribution résidus ─────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(res13, bins=60, color="#2196F3", alpha=0.7, edgecolor="white")
    ax.axvline(0,            color="black", linewidth=1.5, linestyle="--")
    ax.axvline(res13.mean(), color="red",   linewidth=1.5, linestyle="--",
               label=f"μ={res13.mean():.2f}")
    ax.set_title("Distribution des résidus — GCN+LSTM")
    ax.set_xlabel("Erreur (veh/h)"); ax.set_ylabel("Fréquence")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/06_residuals_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 06_residuals_distribution.png")

    # ── Fig 7 : ACF résidus ───────────────────────────────
    from statsmodels.graphics.tsaplots import plot_acf
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(res13, lags=48, ax=ax, color="#2196F3", alpha=0.05)
    ax.set_title("ACF Résidus — GCN+LSTM (lags 0–48)")
    ax.set_xlabel("Lag"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/07_residuals_acf.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 07_residuals_acf.png")

    # ── Fig 8 : MAE par heure ─────────────────────────────
    n_test  = len(t13)
    n_total = len(traffic_data) - config.seq_length - config.pred_length + 1
    val_end = int(0.8 * n_total)
    hours   = np.array([(val_end + i) % 288 // 12 for i in range(n_test)])

    mae_by_hour = [mean_absolute_error(t13[hours==h], p13[hours==h])
                   if (hours==h).sum() > 0 else 0 for h in range(24)]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(24), mae_by_hour, color="#F44336", alpha=0.8, edgecolor="white")
    ax.set_title("MAE par heure — GCN+LSTM (capteur 13)")
    ax.set_xlabel("Heure"); ax.set_ylabel("MAE (veh/h)")
    ax.set_xticks(range(24)); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{OUT}/08_mae_by_hour.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 08_mae_by_hour.png")

    # ── Fig 9 : Q-Q Plot ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 6))
    (osm, osr), (slope, intercept, r) = stats.probplot(res13, dist="norm")
    ax.scatter(osm, osr, alpha=0.4, s=5, color="#2196F3")
    ax.plot(osm, slope * np.array(osm) + intercept, "r--", linewidth=1.5)
    ax.set_title(f"Q-Q Plot Résidus — GCN+LSTM (R={r:.3f})")
    ax.set_xlabel("Quantiles théoriques"); ax.set_ylabel("Quantiles observés")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/09_qq_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 09_qq_residuals.png")

    # ── Fig 10 : GCN+LSTM vs Baseline ────────────────────
    baseline_mae  = mean_absolute_error(t13[1:], t13[:-1])
    baseline_rmse = np.sqrt(mean_squared_error(t13[1:], t13[:-1]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (name, gcn_v, base_v) in zip(axes, [
        ("MAE (veh/h)",  m13["MAE"],  baseline_mae),
        ("RMSE (veh/h)", m13["RMSE"], baseline_rmse),
    ]):
        bars = ax.bar(["Baseline", "GCN+LSTM"], [base_v, gcn_v],
                      color=["#9E9E9E", "#2196F3"], alpha=0.85, edgecolor="white")
        ax.set_title(name); ax.set_ylabel(name); ax.grid(True, alpha=0.3, axis="y")
        for bar, v in zip(bars, [base_v, gcn_v]):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                    f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
    fig.suptitle("GCN+LSTM vs Baseline — Capteur 13", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUT}/10_error_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(); print("✅ 10_error_comparison.png")

    print(f"\n✅ {OUT}/ — 10 figures + modèle sauvegardés")
    print(f"   MAE={metrics['MAE']:.2f} | RMSE={metrics['RMSE']:.2f} | "
          f"MAPE={metrics['MAPE']:.2f}% | R²={metrics['R2']:.4f}")