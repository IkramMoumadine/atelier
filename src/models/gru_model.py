# src/models/gru_model.py

import torch
import torch.nn as nn


class GRUModel(nn.Module):
    def __init__(self, input_size, T_out, hidden_size=128, num_layers=1):
        super(GRUModel, self).__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, T_out)

    def forward(self, x):
        # x shape: (batch, T_in, input_size)
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out 
    
        

""" import torch
import torch.nn as nn

class GRUModel(nn.Module):
    
    def __init__(self, T_in, T_out, hidden_size=128): 
        super(GRUModel, self).__init__()

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, T_out)

    def forward(self, x):

        # (batch, T_in) → (batch, T_in, 1)
        x = x.unsqueeze(-1)

        out, _ = self.gru(x)

        # On prend le dernier timestep
        out = self.fc(out[:, -1, :])

        return out """