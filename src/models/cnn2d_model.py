"""
cnn2d_model.py
==============
CNN 2D — comparaison équitable avec CNN 1D.

Entrée : (batch, 1, n_channels, T_in)
         1 canal image
         n_channels = 5 : vitesse | sin_h | cos_h | sin_d | cos_d
         T_in       = 288 pas de temps

Le CNN 2D voit la fenêtre comme une IMAGE :
  - Axe vertical   (hauteur) = 5 features
  - Axe horizontal (largeur) = 288 timesteps

Noyau (1, 3) : glisse uniquement sur le temps → analogue au CNN 1D
               mais implémenté en Conv2d pour la comparaison architecturale.

Residual learning identique au CNN 1D :
  → Le modèle prédit le DELTA par rapport au dernier pas connu
  → return last_val + delta
"""

import torch
import torch.nn as nn


class CNN2D(nn.Module):
    """
    CNN 2D mono-capteur pour prédiction de séries temporelles.

    Paramètres
    ----------
    T_in       : taille de la fenêtre d'entrée (288)
    T_out      : horizon de prédiction (1)
    n_channels : nombre de features (5)
    dropout    : probabilité de dropout (0.3)
    """

    def __init__(self, T_in: int, T_out: int,
                 n_channels: int = 5, dropout: float = 0.3):
        super().__init__()

        # ── Blocs Conv2D ─────────────────────────────────────────────────────
        # kernel (1, 3) : ne glisse que sur le temps, pas sur les features
        # → préserve la séparabilité des 5 canaux
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2))   # → T_in // 2
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2))   # → T_in // 4
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
            # pas de pool → même taille que CNN 1D block3
        )

        # ── Taille FC calculée automatiquement ───────────────────────────────
        # après 2 MaxPool(1,2) : T_in//4 sur l'axe temps, n_channels intact
        conv_out_h   = n_channels          # hauteur inchangée (pool sur temps)
        conv_out_w   = T_in // 4           # largeur réduite par 2 pools
        fc_in        = 128 * conv_out_h * conv_out_w

        # ── Tête de régression (même structure que CNN 1D) ───────────────────
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout)
        self.fc1     = nn.Linear(fc_in, 128)
        self.fc2     = nn.Linear(128, 64)
        self.relu_fc = nn.ReLU()
        self.fc3     = nn.Linear(64, T_out)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, 1, n_channels, T_in)

        Residual learning identique au CNN 1D :
          - last_val = dernier pas du canal vitesse (canal 0, feature 0)
          - Le réseau prédit le delta
          - Sortie = last_val + delta
        """
        # Dernier pas du canal vitesse : x[:, 0, 0, -1]
        last_val = x[:, 0, 0:1, -1]    # (batch, 1)

        # Centrer le canal vitesse sur last_val (même logique que CNN 1D)
        x_input = x.clone()
        x_input[:, 0, 0, :] = x[:, 0, 0, :] - last_val

        x_input = self.block1(x_input)
        x_input = self.block2(x_input)
        x_input = self.block3(x_input)
        x_input = self.flatten(x_input)
        x_input = self.dropout(x_input)
        x_input = self.relu_fc(self.fc1(x_input))
        x_input = self.relu_fc(self.fc2(x_input))
        delta   = self.fc3(x_input)             # (batch, T_out)

        return last_val + delta                 # (batch, T_out)


# ─────────────────────────────────────────────────────────────────────────────
# Test rapide
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    T_in, T_out, batch, n_ch = 288, 1, 16, 5
    model = CNN2D(T_in, T_out, n_channels=n_ch)
    dummy = torch.randn(batch, 1, n_ch, T_in)
    out   = model(dummy)
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params : {n_params:,}")