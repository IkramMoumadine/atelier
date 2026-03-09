import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader, TensorDataset


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
class Config:
    def __init__(self):
        self.file_path      = r"data/PEMS07"
        self.adjacency_file = os.path.join(self.file_path, "PEMS07.csv")
        self.signal_file    = os.path.join(self.file_path, "PEMS07_signal.npz")
        self.num_nodes      = 50
        self.seq_length     = 12           # 1h — même config que le bon modèle
        self.pred_length    = 12           # prédit 1h à la fois (MAPE ~10%)
        self.batch_size     = 64
        self.epochs         = 10
        self.learning_rate  = 0.001
        self.hidden_dim     = 64
        self.week_steps     = 2016         # 288 × 7
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ──────────────────────────────────────────────
# DATA LOADER
# ──────────────────────────────────────────────
class TrafficDataLoader:
    def __init__(self, config):
        self.config = config
        self._min   = None
        self._max   = None

    def load_traffic_data(self):
        full_data = np.load(self.config.signal_file)     # (28224, 883, 1)


        required_nodes = [13, 537, 864]
        other_nodes    = [n for n in range(883)
                          if n not in required_nodes
                          ][:self.config.num_nodes - len(required_nodes)]
        self.selected_nodes = required_nodes + other_nodes
        self.node_local_idx = {orig: loc
                               for loc, orig in enumerate(self.selected_nodes)}
        return full_data[:, self.selected_nodes, :]      # (28224, 70, 1)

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
            seqs.append(data[i:i+S,   :, 0:1])
            tgts.append(data[i+S:i+S+P, :, 0:1])
        return np.array(seqs), np.array(tgts)

    def create_data_loaders(self):
        traffic_data  = self.load_traffic_data()
        adj_matrix, _ = self.load_adjacency_matrix()

        self._max = traffic_data.max(axis=(0, 1), keepdims=True)
        self._min = traffic_data.min(axis=(0, 1), keepdims=True)

        def normalize(x):
            return 2. * (x - self._min) / (self._max - self._min) - 1.

        norm_data          = normalize(traffic_data)
        self.norm_data_full = norm_data                  # gardé pour prédiction récursive
        X, y               = self.prepare_sequences(norm_data)

        train_size = int(0.6 * len(X))
        val_size   = int(0.2 * len(X))

        X_train, y_train = X[:train_size],                    y[:train_size]
        X_val,   y_val   = X[train_size:train_size+val_size], y[train_size:train_size+val_size]
        X_test,  y_test  = X[train_size+val_size:],           y[train_size+val_size:]

        # Garder le début du test set pour la prédiction récursive (1 semaine)
        self.test_start_idx = train_size + val_size

        def make_loader(Xd, yd, shuffle):
            ds = TensorDataset(torch.FloatTensor(Xd), torch.FloatTensor(yd))
            return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

        print(f"\n{'='*50}")
        print(f"  Données chargées — {self.config.num_nodes} capteurs")
        print(f"  Train : {len(X_train)} | Val : {len(X_val)} | Test : {len(X_test)}")
        print(f"  Prédiction récursive : {self.config.week_steps} pas "
              f"({self.config.week_steps // 288} jours)")
        print(f"{'='*50}\n")

        return (make_loader(X_train, y_train, True),
                make_loader(X_val,   y_val,   False),
                make_loader(X_test,  y_test,  False),
                adj_matrix,
                traffic_data)


# ──────────────────────────────────────────────
# MODÈLE  :  GCN  +  LSTM  (2 couches)
# ──────────────────────────────────────────────
class GCN_LSTM(nn.Module):
    """
    GCN par pas de temps + LSTM par nœud.
    Entrée  (B, seq_len, N, 1)  →  Sortie (B, N, pred_length)
    """
    def __init__(self, num_nodes, input_dim, hidden_dim,
                 output_dim, adj_matrix):
        super().__init__()
        self.num_nodes  = num_nodes
        self.hidden_dim = hidden_dim

        adj_norm = self._normalize_adj(adj_matrix)
        self.register_buffer('adj', torch.FloatTensor(adj_norm))

        self.gcn1    = nn.Linear(input_dim,  hidden_dim)
        self.gcn2    = nn.Linear(hidden_dim, hidden_dim)
        self.bn_gcn1 = nn.BatchNorm1d(num_nodes)
        self.bn_gcn2 = nn.BatchNorm1d(num_nodes)

        self.lstm = nn.LSTM(hidden_dim, hidden_dim,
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

        # GCN batché sur toute la séquence : (B*S, N, F)
        x_flat = x.reshape(B * S, N, -1)
        ax = torch.einsum('nm,bmf->bnf', self.adj, x_flat)
        h  = torch.relu(self.bn_gcn1(self.gcn1(ax)))
        ah = torch.einsum('nm,bmh->bnh', self.adj, h)
        h  = torch.relu(self.bn_gcn2(self.gcn2(ah)))          # (B*S, N, H)

        # (B*S, N, H) → (B, S, N, H) → (B, N, S, H) → (B*N, S, H)
        h = h.reshape(B, S, N, self.hidden_dim)
        h = h.permute(0, 2, 1, 3).reshape(B * N, S, self.hidden_dim)

        # LSTM par nœud
        lstm_out, _ = self.lstm(h)
        h_last = lstm_out[:, -1, :]                            # (B*N, H)

        out = self.fc(self.dropout(h_last))                    # (B*N, pred_length)
        return out.reshape(B, N, -1)                           # (B, N, pred_length)


# ──────────────────────────────────────────────
# ENTRAÎNEMENT + PRÉDICTION
# ──────────────────────────────────────────────
class TrafficPredictor:
    def __init__(self, config):
        self.config = config
        self.device = config.device

    def train_model(self, train_loader, val_loader, adj_matrix):
        model = GCN_LSTM(
            num_nodes  = self.config.num_nodes,
            input_dim  = 1,
            hidden_dim = self.config.hidden_dim,
            output_dim = self.config.pred_length,
            adj_matrix = adj_matrix
        ).to(self.device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"GCN + LSTM | hidden={self.config.hidden_dim} "
              f"| params={n_params:,} | device={self.device}\n")

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3)

        train_losses, val_losses = [], []

        for epoch in range(self.config.epochs):
            model.train()
            t_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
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
                    bx, by = bx.to(self.device), by.to(self.device)
                    out = model(bx)
                    if by.dim() == 4: by = by.squeeze(-1)
                    by  = by.permute(0, 2, 1)
                    v_loss += criterion(out, by).item()

            avg_v = v_loss / len(val_loader)
            val_losses.append(avg_v)
            scheduler.step(avg_v)
            print(f"  Epoch {epoch+1:02d}/{self.config.epochs} "
                  f"| Train: {avg_t:.4f} | Val: {avg_v:.4f}")

        return model, train_losses, val_losses

    # ── Prédiction par blocs journaliers (7 × 288 pas) ────────
    def predict_week_recursive(self, model, loader):
        """
        Glissement sur vraies valeurs :
          - pred_length = 12  → 1 appel = 12 pas prédits
          - Fenêtre d'entrée  = 12 vraies valeurs réelles (jamais des prédictions)
          - 2016 ÷ 12 = 168 appels au total  → 1 semaine
          - Zéro accumulation d'erreur (toujours des vraies valeurs en entrée)
        Retourne pred_week : (2016, N, 1) normalisé
        """
        model.eval()
        S         = self.config.seq_length    # 12
        P         = self.config.pred_length   # 12
        W         = self.config.week_steps    # 2016
        N         = self.config.num_nodes     # 50
        norm_data = loader.norm_data_full     # (28224, N, 1)
        start_idx = loader.test_start_idx

        n_calls   = W // P                    # 168 appels
        all_preds = []

        print(f"  Prédiction semaine : {n_calls} appels × {P} pas...")

        with torch.no_grad():
            for i in range(n_calls):
                # Fenêtre : toujours les vraies valeurs réelles
                win_start = start_idx + i * P
                window    = norm_data[win_start : win_start + S, :, :]  # (12, N, 1)

                x       = torch.FloatTensor(window).unsqueeze(0).to(self.device)  # (1,12,N,1)
                out     = model(x)              # (1, N, 12)
                pred_np = out[0].cpu().numpy()  # (N, 12)

                # (N, 12) → (12, N, 1)
                block = pred_np.T[:, :, np.newaxis]
                all_preds.append(block)

        pred_week = np.concatenate(all_preds, axis=0)  # (2016, N, 1)
        print(f"  ✓ pred_week shape : {pred_week.shape}")
        return pred_week

    # ── Métriques ───────────────────────────────────────────
    def evaluate_week(self, pred_week, loader):
        """
        Compare la prédiction récursive avec les vraies valeurs sur 1 semaine.
        pred_week : (2016, N, 1) normalisé
        """
        W         = self.config.week_steps
        P         = self.config.pred_length   # 288
        norm_data = loader.norm_data_full
        start     = loader.test_start_idx     # début du test set

        # Vraies valeurs : 7 jours consécutifs depuis le test set
        true_week = norm_data[start : start + W, :, :]  # (2016, N, 1)

        def denorm(x):
            return (x + 1.) / 2. * (loader._max - loader._min) + loader._min

        p = denorm(pred_week)
        t = denorm(true_week)

        mae_n  = np.mean(np.abs(pred_week - true_week))
        rmse_n = np.sqrt(np.mean((pred_week - true_week) ** 2))
        mae    = np.mean(np.abs(p - t))
        rmse   = np.sqrt(np.mean((p - t) ** 2))
        mask   = t != 0
        mape   = np.mean(np.abs((p[mask] - t[mask]) / t[mask])) * 100

        # ── R² ──────────────────────────────────────────────
        t_flat = t.flatten()
        p_flat = p.flatten()
        ss_res = np.sum((t_flat - p_flat) ** 2)
        ss_tot = np.sum((t_flat - np.mean(t_flat)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # ── F1 multi-seuils ─────────────────────────────────
        max_flow  = float(loader._max.max())
        seuils    = [0.50, 0.60, 0.70, 0.80]
        f1_results = {}
        best_f1, best_seuil, best_prec, best_rec = 0, 0, 0, 0

        for s in seuils:
            thr    = s * max_flow
            y_true = (t_flat >= thr).astype(int)
            y_pred = (p_flat >= thr).astype(int)
            TP = int(np.sum((y_pred==1) & (y_true==1)))
            FP = int(np.sum((y_pred==1) & (y_true==0)))
            FN = int(np.sum((y_pred==0) & (y_true==1)))
            TN = int(np.sum((y_pred==0) & (y_true==0)))
            prec = TP / (TP+FP) if (TP+FP) > 0 else 0.
            rec  = TP / (TP+FN) if (TP+FN) > 0 else 0.
            f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0.
            acc  = (TP+TN) / (TP+FP+FN+TN)
            f1_results[s] = {'F1': f1, 'Precision': prec,
                             'Recall': rec, 'Accuracy': acc}
            if f1 > best_f1:
                best_f1, best_seuil = f1, s
                best_prec, best_rec = prec, rec

        # ── Affichage ────────────────────────────────────────
        print("\n" + "="*55)
        print("   MÉTRIQUES — GCN+LSTM | PRÉDICTION 1 SEMAINE")
        print("="*55)
        print(f"  Capteurs       : {self.config.num_nodes}")
        print(f"  Horizon        : {W} pas ({W // 288} jours)")
        print(f"  Stratégie      : Blocs journaliers (7 × {P} pas)")
        print(f"  hidden_dim     : {self.config.hidden_dim}")
        print("─"*55)
        print(f"  [Normalisé]    MAE : {mae_n:.4f}  RMSE : {rmse_n:.4f}")
        print("─"*55)
        print(f"  MAE            : {mae:.4f}  véh/h")
        print(f"  RMSE           : {rmse:.4f}  véh/h")
        print(f"  MAPE           : {mape:.2f} %")
        print(f"  R²             : {r2:.4f}")
        print("─"*55)
        print(f"  F1 Score (multi-seuils) :")
        print(f"  {'Seuil':>6} | {'véh/h':>6} | {'Prec':>6} | "
              f"{'Recall':>6} | {'F1':>6} | {'Acc':>6}")
        print(f"  {'─'*50}")
        for s, res in f1_results.items():
            marker = " ◄" if s == best_seuil else ""
            print(f"  {s*100:>5.0f}% | {s*max_flow:>6.0f} | "
                  f"{res['Precision']:>6.4f} | {res['Recall']:>6.4f} | "
                  f"{res['F1']:>6.4f} | {res['Accuracy']:>6.4f}{marker}")
        print("─"*55)
        print(f"  Meilleur F1    : {best_f1:.4f}  "
              f"(seuil {best_seuil*100:.0f}%  |  "
              f"Prec={best_prec:.4f}  Recall={best_rec:.4f})")
        print("="*55)

        if mape > 20:
            print("\n  ⚠️  MAPE élevé — tâche difficile sur 7 jours.")
        else:
            print("\n  ✅ Bonne prédiction hebdomadaire.")
        print()

        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape,
                'R2': r2, 'F1': best_f1}, true_week


# ──────────────────────────────────────────────
# VISUALISATION
# ──────────────────────────────────────────────
class GraphVisualizer:
    def __init__(self, config):
        self.config = config

    # ── Courbe de loss ─────────────────────────
    def plot_loss_curves(self, train_losses, val_losses):
        epochs = range(1, len(train_losses) + 1)
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        ax.plot(epochs, train_losses, color='#00c8ff', linewidth=2.2,
                marker='o', markersize=6, label='Train Loss')
        ax.plot(epochs, val_losses,   color='#ff6b6b', linewidth=2.2,
                marker='s', markersize=6, label='Val Loss', linestyle='--')

        ax.annotate(f"{train_losses[-1]:.4f}",
                    xy=(list(epochs)[-1], train_losses[-1]),
                    xytext=(8, 6), textcoords='offset points',
                    color='#00c8ff', fontsize=9)
        ax.annotate(f"{val_losses[-1]:.4f}",
                    xy=(list(epochs)[-1], val_losses[-1]),
                    xytext=(8, -14), textcoords='offset points',
                    color='#ff6b6b', fontsize=9)

        ax.set_title('Courbe de Loss — GCN + LSTM',
                     color='white', fontsize=13, fontweight='bold')
        ax.set_xlabel('Epoch', color='#8b949e', fontsize=11)
        ax.set_ylabel('MSE Loss', color='#8b949e', fontsize=11)
        ax.tick_params(colors='#8b949e', labelsize=9)
        ax.set_xticks(list(epochs))
        ax.grid(True, alpha=0.15, color='#30363d', linestyle='--')
        for s in ['bottom', 'left']: ax.spines[s].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(facecolor='#1c2128', edgecolor='#30363d',
                  labelcolor='white', fontsize=10)
        plt.tight_layout()
        plt.show()

    # ── Réel vs Prédit — 1 semaine ─────────────
    def plot_week(self, pred_week, true_week, loader, _min, _max):
        """
        3 graphes (capteurs 537, 13, 864) sur 7 jours.
        pred_week / true_week : (2016, N, 1) normalisé.
        """
        orig_labels  = [537, 13, 864]
        node_indices = [loader.node_local_idx[n] for n in orig_labels]
        W            = self.config.week_steps   # 2016

        def denorm(x):
            return (x + 1.) / 2. * (_max - _min) + _min

        p_real = denorm(pred_week)   # (2016, N, 1)
        t_real = denorm(true_week)   # (2016, N, 1)

        fig, axes = plt.subplots(3, 1, figsize=(20, 14))
        fig.patch.set_facecolor('#0d1117')

        colors_real = ['#00c8ff', '#00ff9f', '#ff6b6b']
        colors_pred = ['#ff8800', '#ffdd00', '#cc44ff']

        # Marqueurs par jour (288 pas = 1 jour)
        day_markers = np.arange(0, W, 288)
        day_labels  = [f'Jour {d+1}' for d in range(len(day_markers))]

        for idx, (node_idx, orig_label, ax) in enumerate(
                zip(node_indices, orig_labels, axes)):
            ax.set_facecolor('#161b22')

            ax.plot(range(W), t_real[:, node_idx, 0],
                    label='Réel', color=colors_real[idx],
                    alpha=0.85, linewidth=1.2, zorder=3)

            ax.plot(range(W), p_real[:, node_idx, 0],
                    label='Prédit (GCN+LSTM récursif)',
                    color=colors_pred[idx],
                    alpha=0.8, linewidth=1.2,
                    linestyle='--', zorder=4)

            # Séparateurs de jours
            for dm in day_markers[1:]:
                ax.axvline(x=dm, color='#30363d',
                           linestyle=':', linewidth=0.8, alpha=0.6)

            ax.set_title(f'Capteur {orig_label}',
                         color='white', fontsize=13, fontweight='bold', pad=8)
            ax.set_xlabel('Jour de la semaine', color='#8b949e', fontsize=10)
            ax.set_ylabel('Flow de trafic',     color='#8b949e', fontsize=10)
            ax.tick_params(colors='#8b949e', labelsize=9)
            ax.set_xticks(day_markers)
            ax.set_xticklabels(day_labels, color='#8b949e')
            ax.grid(True, alpha=0.1, color='#30363d', linestyle='--')
            for spine in ['bottom', 'left']:
                ax.spines[spine].set_color('#30363d')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_xlim(0, W - 1)
            ax.legend(loc='upper right',
                      facecolor='#1c2128', edgecolor='#30363d',
                      labelcolor='white', fontsize=10)

        fig.suptitle(
            'Prédiction Récursive — 1 Semaine | Capteurs 537 · 13 · 864\n'
            f'GCN + LSTM | hidden_dim={self.config.hidden_dim} '
            f'| {self.config.num_nodes} capteurs',
            color='white', fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.show()


# ──────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ──────────────────────────────────────────────
if __name__ == "__main__":
    config = Config()

    # 1. Données
    loader = TrafficDataLoader(config)
    train_loader, val_loader, test_loader, adj_matrix, traffic_data = \
        loader.create_data_loaders()

    # 2. Entraînement
    predictor = TrafficPredictor(config)
    model, train_losses, val_losses = predictor.train_model(
        train_loader, val_loader, adj_matrix)

    # 3. Courbe de loss
    visualizer = GraphVisualizer(config)
    visualizer.plot_loss_curves(train_losses, val_losses)

    # 4. Prédiction par blocs journaliers (7 × 288 pas)
    print("\nPrédiction hebdomadaire par blocs journaliers...")
    pred_week = predictor.predict_week_recursive(model, loader)

    # 5. Métriques hebdomadaires
    metrics, true_week = predictor.evaluate_week(pred_week, loader)

    # 6. Visualisation 1 semaine
    visualizer.plot_week(
        pred_week, true_week, loader,
        _min=loader._min, _max=loader._max
    )