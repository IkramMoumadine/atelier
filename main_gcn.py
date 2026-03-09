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
        self.file_path    = r"data/PEMS07"
        self.adjacency_file = os.path.join(self.file_path, "PEMS07.csv")
        self.signal_file    = os.path.join(self.file_path, "PEMS07_signal.npz")
        self.num_nodes    = 50
        self.seq_length   = 12
        self.pred_length  = 2
        self.batch_size   = 32
        self.epochs       = 30
        self.learning_rate = 0.001
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ──────────────────────────────────────────────
# DATA LOADER
# ──────────────────────────────────────────────
class TrafficDataLoader:
    def __init__(self, config):
        self.config = config
        self._min = None
        self._max = None

    def load_adjacency_matrix(self):
        df = pd.read_csv(self.config.adjacency_file)
        # selected_nodes doit être chargé avant (via load_traffic_data)
        sel = self.selected_nodes
        n   = len(sel)
        # Mapping nœud original → index local
        orig_to_loc = {orig: loc for loc, orig in enumerate(sel)}

        adj_matrix      = np.zeros((n, n))
        distance_matrix = np.zeros((n, n))

        for _, row in df.iterrows():
            i, j, distance = int(row['from']), int(row['to']), float(row['cost'])
            if i in orig_to_loc and j in orig_to_loc:
                li, lj = orig_to_loc[i], orig_to_loc[j]
                adj_matrix[li, lj] = 1
                adj_matrix[lj, li] = 1
                distance_matrix[li, lj] = distance
                distance_matrix[lj, li] = distance

        return adj_matrix, distance_matrix

    def load_traffic_data(self):
        full_data = np.load(self.config.signal_file)


        # Nœuds obligatoires : 537, 13, 864
        required_nodes = [13, 537, 864]
        # Compléter avec d'autres nœuds jusqu'à num_nodes=50
        other_nodes = [n for n in range(883)
                       if n not in required_nodes][:self.config.num_nodes - len(required_nodes)]
        self.selected_nodes = required_nodes + other_nodes  # liste de 50 indices
        # Sauvegarder le mapping index_local → index_original
        self.node_local_idx = {orig: loc for loc, orig in enumerate(self.selected_nodes)}

        return full_data[:, self.selected_nodes, :]   # (28224, 50, 1)

    def prepare_sequences(self, data, seq_length=None, pred_length=None):
        if seq_length  is None: seq_length  = self.config.seq_length
        if pred_length is None: pred_length = self.config.pred_length
        sequences, targets = [], []
        for i in range(len(data) - seq_length - pred_length + 1):
            sequences.append(data[i : i+seq_length,           :, 0:1])
            targets.append  (data[i+seq_length : i+seq_length+pred_length, :, 0:1])
        return np.array(sequences), np.array(targets)

    def create_data_loaders(self):
        # ⚠️ Charger traffic EN PREMIER pour initialiser self.selected_nodes
        traffic_data   = self.load_traffic_data()   # (28224, 50, 1)
        adj_matrix, _  = self.load_adjacency_matrix()

        # Normalisation [-1, 1]
        self._max = traffic_data.max(axis=(0, 1), keepdims=True)
        self._min = traffic_data.min(axis=(0, 1), keepdims=True)

        def normalize(x):
            x = (x - self._min) / (self._max - self._min)
            return 2. * x - 1.

        traffic_data_norm = normalize(traffic_data)

        X, y = self.prepare_sequences(traffic_data_norm)

        train_size = int(0.6 * len(X))
        val_size   = int(0.2 * len(X))

        X_train, y_train = X[:train_size],                      y[:train_size]
        X_val,   y_val   = X[train_size:train_size+val_size],   y[train_size:train_size+val_size]
        X_test,  y_test  = X[train_size+val_size:],             y[train_size+val_size:]

        def make_loader(Xd, yd, shuffle):
            ds = TensorDataset(torch.FloatTensor(Xd), torch.FloatTensor(yd))
            return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

        return (make_loader(X_train, y_train, True),
                make_loader(X_val,   y_val,   False),
                make_loader(X_test,  y_test,  False),
                adj_matrix,
                traffic_data)          # ← données brutes pour la visu


# ──────────────────────────────────────────────
# MODÈLE  :  GCN uniquement  (pas de LSTM)
# ──────────────────────────────────────────────
class PureGCN(nn.Module):
    """
    GCN pur (sans LSTM).
    Architecture :
        Pour chaque pas de temps  →  2 couches GCN
        Aplatissement temporel    →  concaténation des seq_length sorties
        MLP final                 →  prédiction (pred_length) par nœud
    """
    def __init__(self, num_nodes, input_dim, hidden_dim,
                 output_dim, seq_length, adj_matrix):
        super().__init__()
        self.num_nodes  = num_nodes
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.seq_length = seq_length

        adj_norm = self._normalize_adj(adj_matrix)
        self.register_buffer('adj', torch.FloatTensor(adj_norm))

        # Couches GCN partagées sur chaque pas de temps
        self.gcn1 = nn.Linear(input_dim,  hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)

        # MLP final : (seq_length * hidden_dim) → output_dim
        self.fc1 = nn.Linear(seq_length * hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

        self.dropout = nn.Dropout(0.2)

    @staticmethod
    def _normalize_adj(adj):
        adj = adj + np.eye(adj.shape[0])
        d   = np.sum(adj, axis=1)
        d_inv_sqrt = np.power(d, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        D = np.diag(d_inv_sqrt)
        return D @ adj @ D

    def forward(self, x):
        # x : (batch, seq_len, num_nodes, input_dim)
        batch_size, seq_len, num_nodes, _ = x.shape
        gcn_outs = []

        for t in range(seq_len):
            xt = x[:, t, :, :]                                        # (B, N, F)
            # adj : (N, N)  @ xt : (B, N, F)  → utiliser einsum
            ax = torch.einsum('nm,bmf->bnf', self.adj, xt)            # (B, N, F)
            h  = torch.relu(self.gcn1(ax))                            # (B, N, H)
            ah = torch.einsum('nm,bmh->bnh', self.adj, h)             # (B, N, H)
            h  = torch.relu(self.gcn2(ah))                            # (B, N, H)
            gcn_outs.append(h)

        # Concaténer sur la dimension temporelle → (B, N, seq_len * H)
        h_cat = torch.cat(gcn_outs, dim=-1)

        # MLP par nœud
        out = torch.relu(self.fc1(self.dropout(h_cat)))          # (B, N, H)
        out = self.fc2(out)                                       # (B, N, output_dim)
        return out   # (batch, num_nodes, pred_length)


# ──────────────────────────────────────────────
# ENTRAÎNEMENT
# ──────────────────────────────────────────────
class TrafficPredictor:
    def __init__(self, config):
        self.config = config
        self.device = config.device

    def train_model(self, train_loader, val_loader, adj_matrix):
        model = PureGCN(
            num_nodes  = self.config.num_nodes,
            input_dim  = 1,
            hidden_dim = 64,
            output_dim = self.config.pred_length,
            seq_length = self.config.seq_length,
            adj_matrix = adj_matrix
        ).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)

        train_losses, val_losses = [], []
        print(f"\nEntraînement GCN (sans LSTM) sur {self.device}")

        for epoch in range(self.config.epochs):
            # --- Train ---
            model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_x)  # (B, N, pred_length)

                # batch_y : (B, pred_length, N, 1) → (B, N, pred_length)
                if batch_y.dim() == 4:
                    batch_y = batch_y.squeeze(-1)          # (B, pred_length, N)
                batch_y = batch_y.permute(0, 2, 1)         # (B, N, pred_length)

                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            avg_train = train_loss / len(train_loader)
            train_losses.append(avg_train)

            # --- Val ---
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    outputs = model(batch_x)
                    if batch_y.dim() == 4:
                        batch_y = batch_y.squeeze(-1)
                    batch_y = batch_y.permute(0, 2, 1)
                    val_loss += criterion(outputs, batch_y).item()

            avg_val = val_loss / len(val_loader)
            val_losses.append(avg_val)
            print(f"  Epoch {epoch+1}/{self.config.epochs} "
                  f"| Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        return model, train_losses, val_losses

    # ── Inférence sur test_loader → (T_test, N, 1) ──
    def predict(self, model, test_loader):
        model.eval()
        all_preds  = []
        all_truths = []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                out = model(batch_x)                        # (B, N, pred_length=2)
                # On garde le 1er pas prédit (t+5min) → (B, N, 1)
                all_preds.append(out[:, :, 0:1].cpu().numpy())

                # Vérité terrain : (B, pred_length, N, 1) → (B, N, pred_length)
                if batch_y.dim() == 4:
                    batch_y = batch_y.squeeze(-1)
                batch_y = batch_y.permute(0, 2, 1)         # (B, N, pred_length)
                all_truths.append(batch_y[:, :, 0:1].cpu().numpy())

        preds  = np.concatenate(all_preds,  axis=0)        # (T_test, N, 1)
        truths = np.concatenate(all_truths, axis=0)        # (T_test, N, 1)
        return preds, truths

    # ── Calcul RMSE / MAE / MAPE (espace dénormalisé) ──
    def evaluate(self, preds, truths, _min, _max):
        """
        preds, truths : (T_test, N, pred_length) en espace normalisé [-1, 1]
        Dénormalise avant de calculer les métriques.
        """
        def denorm(x):
            return (x + 1.) / 2. * (_max - _min) + _min

        p = denorm(preds)    # (T_test, N, pred_length)
        t = denorm(truths)   # (T_test, N, pred_length)

        mae  = np.mean(np.abs(p - t))
        rmse = np.sqrt(np.mean((p - t) ** 2))
        mask = t != 0
        mape = np.mean(np.abs((p[mask] - t[mask]) / t[mask])) * 100

        print("\n" + "="*50)
        print("    MÉTRIQUES SUR LE TEST SET — GCN")
        print("="*50)
        print(f"  Horizon prédit : {self.config.pred_length} pas "
              f"({self.config.pred_length * 5} min)")
        print(f"  MAE  : {mae:.4f}")
        print(f"  RMSE : {rmse:.4f}")
        print(f"  MAPE : {mape:.2f} %")
        print("="*50 + "\n")

        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}


# ──────────────────────────────────────────────
# VISUALISATION  :  Réel vs Prédit
# ──────────────────────────────────────────────
class GraphVisualizer:
    def __init__(self, config):
        self.config = config

    def plot_traffic_flow_one_day(self, traffic_data, loader,
                                   predictions=None, _min=None, _max=None):
        """
        3 graphes séparés (capteurs 537, 13, 864).
        Chaque graphe : courbe réelle (pleine) + courbe prédite (pointillée).
        predictions : (T_test, N, 1) en espace normalisé — pred_length=2 (10 min).
        """
        orig_labels  = [537, 13, 864]
        node_indices = [loader.node_local_idx[n] for n in orig_labels]
        time_points  = min(288, traffic_data.shape[0])

        # ── Dénormalisation des prédictions ──────────────────────────────
        pred_raw = None
        if predictions is not None and _min is not None and _max is not None:
            pred_raw = (predictions + 1.) / 2. * (_max - _min) + _min  # (T_test, N, 1)

        fig, axes = plt.subplots(3, 1, figsize=(16, 14))
        fig.patch.set_facecolor('#0d1117')

        colors_real = ['#00c8ff', '#00ff9f', '#ff6b6b']
        colors_pred = ['#ff8800', '#ffdd00', '#cc44ff']

        hour_markers = np.arange(0, 288, 12)
        hour_labels  = [f'{h // 12:02d}:00' for h in hour_markers]

        for idx, (node_idx, orig_label, ax) in enumerate(zip(node_indices, orig_labels, axes)):
            ax.set_facecolor('#161b22')

            # ── Courbe réelle ──
            flow_real = traffic_data[:time_points, node_idx, 0]
            ax.plot(range(time_points), flow_real,
                    label='Réel', color=colors_real[idx],
                    alpha=0.9, linewidth=1.8, zorder=3)

            # ── Courbe prédite : T_test points, décalés de seq_length ──
            if pred_raw is not None:
                pred_len  = min(time_points, pred_raw.shape[0])
                flow_pred = pred_raw[:pred_len, node_idx, 0]
                offset    = self.config.seq_length   # décalage de 12 pas
                x_pred    = np.arange(offset, offset + pred_len)
                ax.plot(x_pred, flow_pred,
                        label='Prédit (GCN — t+5min)',
                        color=colors_pred[idx],
                        alpha=0.85, linewidth=1.8,
                        linestyle='--', zorder=4)

            # ── Style ──
            ax.set_title(f'Capteur {orig_label}',
                         color='white', fontsize=13, fontweight='bold', pad=8)
            ax.set_xlabel('Heure de la journée', color='#8b949e', fontsize=10)
            ax.set_ylabel('Flow de trafic',       color='#8b949e', fontsize=10)
            ax.tick_params(colors='#8b949e', labelsize=9)
            ax.set_xticks(hour_markers)
            ax.set_xticklabels(hour_labels, rotation=45, color='#8b949e')
            ax.grid(True, alpha=0.15, color='#30363d', linestyle='--')
            for spine in ['bottom', 'left']:
                ax.spines[spine].set_color('#30363d')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_xlim(0, time_points - 1)
            ax.legend(loc='upper right',
                      facecolor='#1c2128', edgecolor='#30363d',
                      labelcolor='white', fontsize=10, framealpha=0.9)

        fig.suptitle('Flow de Trafic — 1 Jour | Capteurs 537 · 13 · 864\n'
                     'GCN (sans LSTM) — pred_length=2 (10 min)',
                     color='white', fontsize=15, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.show()

    def plot_loss_curves(self, train_losses, val_losses):
        """Affiche la courbe de Train Loss et Val Loss par epoch."""
        epochs = range(1, len(train_losses) + 1)

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        # Courbes
        ax.plot(epochs, train_losses,
                color='#00c8ff', linewidth=2.2, marker='o',
                markersize=6, label='Train Loss', zorder=3)
        ax.plot(epochs, val_losses,
                color='#ff6b6b', linewidth=2.2, marker='s',
                markersize=6, label='Val Loss', linestyle='--', zorder=4)

        # Annotation valeur finale
        ax.annotate(f"{train_losses[-1]:.4f}",
                    xy=(epochs[-1], train_losses[-1]),
                    xytext=(8, 6), textcoords='offset points',
                    color='#00c8ff', fontsize=9)
        ax.annotate(f"{val_losses[-1]:.4f}",
                    xy=(epochs[-1], val_losses[-1]),
                    xytext=(8, -12), textcoords='offset points',
                    color='#ff6b6b', fontsize=9)

        # Style
        ax.set_title('Courbe de Loss — GCN (sans LSTM)',
                     color='white', fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel('Epoch', color='#8b949e', fontsize=11)
        ax.set_ylabel('MSE Loss', color='#8b949e', fontsize=11)
        ax.tick_params(colors='#8b949e', labelsize=9)
        ax.set_xticks(list(epochs))
        ax.grid(True, alpha=0.15, color='#30363d', linestyle='--')
        for spine in ['bottom', 'left']:
            ax.spines[spine].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(facecolor='#1c2128', edgecolor='#30363d',
                  labelcolor='white', fontsize=10, framealpha=0.9)

        fig.patch.set_facecolor('#0d1117')
        plt.tight_layout()
        plt.show()


# ──────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ──────────────────────────────────────────────
if __name__ == "__main__":
    config = Config()

    # 1. Chargement des données
    loader = TrafficDataLoader(config)
    train_loader, val_loader, test_loader, adj_matrix, traffic_data = \
        loader.create_data_loaders()

    # 2. Entraînement GCN
    predictor = TrafficPredictor(config)
    model, train_losses, val_losses = predictor.train_model(
        train_loader, val_loader, adj_matrix
    )

    # 3. Courbe de loss
    visualizer = GraphVisualizer(config)
    visualizer.plot_loss_curves(train_losses, val_losses)

    # 4. Prédiction sur le test set
    predictions, truths = predictor.predict(model, test_loader)  # (T_test, 50, 1)

    # 5. Métriques RMSE / MAE / MAPE
    metrics = predictor.evaluate(predictions, truths, loader._min, loader._max)

    # 6. Visualisation Réel vs Prédit pour capteurs 537, 13, 864
    visualizer.plot_traffic_flow_one_day(
        traffic_data,
        loader=loader,
        predictions=predictions,
        _min=loader._min,
        _max=loader._max
    )