import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # x : [batch_size, num_nodes, in_features]
        x = torch.matmul(adj, x)
        x = self.linear(x)
        return F.relu(x)


class GCN(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim):
        super(GCN, self).__init__()

        self.gcn1 = GCNLayer(in_features, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)

        # Sortie = 1 valeur par capteur
        self.fc = nn.Linear(hidden_dim, 1)

        self.num_nodes = num_nodes

    def forward(self, x, adj):
        # x : [batch_size, seq_len, num_nodes]

        # On prend uniquement le dernier pas temporel
        x = x[:, -1, :]  # [batch_size, num_nodes]

        # Ajouter dimension feature
        x = x.unsqueeze(-1)  # [batch_size, num_nodes, 1]

        x = self.gcn1(x, adj)
        x = self.gcn2(x, adj)

        x = self.fc(x)  # [batch_size, num_nodes, 1]

        x = x.squeeze(-1)  # [batch_size, num_nodes]

        return x