"""
cnn_model.py
============
Architecture CNN 1D — version multi-canaux.

Changement vs version précédente :
  ✅ in_channels=5 au lieu de 1 (vitesse + 4 features temporelles sin/cos)
  → Le modèle voit simultanément le signal de vitesse ET le contexte temporel
    (heure de la journée, jour de la semaine) sur toute la fenêtre d'entrée.
"""

import torch
import torch.nn as nn


class CNN1DBlock(nn.Module):
    """
    Bloc élémentaire : Conv1d → BatchNorm → ReLU → MaxPool (optionnel).
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, pool: bool = False):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels,
                              kernel_size, padding='same')
        self.bn   = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        # MaxPool réduit la longueur de moitié
        self.pool = nn.MaxPool1d(kernel_size=2) if pool else nn.Identity()

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class CNN1D(nn.Module):
    """
    CNN 1D multi-canaux pour prédiction de séries temporelles.

    Entrée  : (batch, n_channels, T_in)
              n_channels=5 : vitesse | sin_hour | cos_hour | sin_day | cos_day
    Sortie  : (batch, T_out)

    Architecture :
        Conv block 1  : n_channels → 32  canaux, pool  → T_in//2
        Conv block 2  : 32 → 64  canaux, pool           → T_in//4
        Conv block 3  : 64 → 128 canaux                 → T_in//4
        Flatten → Dropout → FC(64) → FC(T_out)

    Paramètres
    ----------
    T_in       : taille de la fenêtre d'entrée
    T_out      : horizon de prédiction
    n_channels : nombre de canaux d'entrée (défaut 5 avec features temporelles)
    dropout    : probabilité de dropout (défaut 0.3)
    """

    def __init__(self, T_in, T_out, n_channels=5, dropout=0.3):
        super().__init__()
        self.block1 = CNN1DBlock(n_channels, 32, kernel_size=3, pool=True)
        self.block2 = CNN1DBlock(32, 64, kernel_size=3, pool=True)
        self.block3 = CNN1DBlock(64, 128, kernel_size=3, pool=False)
        
        conv_out_len = T_in // 4
        fc_in_features = 128 * conv_out_len

        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout)
        self.fc1     = nn.Linear(fc_in_features, 128)  # 64→128
        self.fc2     = nn.Linear(128, 64)               # couche ajoutée
        self.relu_fc = nn.ReLU()
        self.fc3     = nn.Linear(64, T_out)             # sortie

    def forward(self, x):
        last_val = x[:, 0, -1:]                  # (batch, 1) — dernier pas connu
        
        # Soustraire last_val du canal signal → le CNN voit les VARIATIONS
        x_input = x.clone()
        x_input[:, 0, :] = x[:, 0, :] - last_val  # centre le signal sur 0
        
        x_input = self.block1(x_input)
        x_input = self.block2(x_input)
        x_input = self.block3(x_input)
        x_input = self.flatten(x_input)
        x_input = self.dropout(x_input)
        x_input = self.relu_fc(self.fc1(x_input))
        x_input = self.relu_fc(self.fc2(x_input))
        delta   = self.fc3(x_input)              # prédit le DELTA
        
        return last_val + delta                  # reconstruit la valeur absolue

# ─────────────────────────────────────────────────────────────────────────────
# Test rapide
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    T_in, T_out, batch, n_ch = 288, 1, 16, 5
    model = CNN1D(T_in, T_out, n_channels=n_ch)
    dummy = torch.randn(batch, n_ch, T_in)
    out   = model(dummy)
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params : {n_params:,}")