# Satellite Imagery – Modelle
#   'early'  : S2+S1 als Kanäle gestapelt in EIN ResNet18 (bisheriges Modell)
#   'concat' : zwei ResNet18 (S2 / S1), Merkmale aneinandergehängt -> Klassifikator
#   'gated'  : zwei ResNet18, ein kleines Netz gewichtet pro Bild S2 vs. S1 (Gewichte auslesbar)
import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 19
N_S2 = 10
RGB_IDX = (2, 1, 0)     # Position von B04 (Rot), B03 (Grün), B02 (Blau) in S2_BANDS = Reihenfolge der ImageNet-Kanäle


def resnet18_encoder(in_channels, rgb_idx=None, init_conv1=True, dropout=0.0):
    """ResNet18 (ImageNet) mit in_channels Eingängen, fc = Identity -> gibt 512 Merkmale aus.
    init_conv1: RGB-Kanäle bekommen die ImageNet-Filter, alle übrigen deren Mittelwert.
    Skalierung 3/in_channels, damit die Aktivierungen etwa so groß bleiben wie bei 3 Kanälen.
    dropout: Dropout auf den 512 Merkmalen (gegen Overfitting), 0 = aus."""
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    old = m.conv1.weight.data.clone()                             # (64, 3, 7, 7)
    m.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if init_conv1:
        with torch.no_grad():
            w = old.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
            if rgb_idx is not None:
                for i, c in enumerate(rgb_idx):
                    w[:, c] = old[:, i]
            m.conv1.weight.copy_(w * 3 / in_channels)
    if dropout > 0:
        # NEU: Dropout hinter dem Pooling. Hat keine Gewichte -> model.pth bleibt kompatibel
        m.avgpool = nn.Sequential(m.avgpool, nn.Dropout(dropout))
    m.fc = nn.Identity()
    return m


class DualEncoder(nn.Module):
    """Getrennte Encoder für S2 (Kanäle 0-9) und S1 (Kanäle 10-11)."""

    def __init__(self, fusion='concat', init_conv1=True, dropout=0.0):
        super().__init__()
        self.fusion = fusion
        self.enc_s2 = resnet18_encoder(N_S2, RGB_IDX, init_conv1, dropout)
        self.enc_s1 = resnet18_encoder(2, None, init_conv1, dropout)
        if fusion == 'concat':
            self.fc = nn.Linear(1024, NUM_CLASSES)
        elif fusion == 'gated':
            self.gate = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 2))
            self.fc = nn.Linear(512, NUM_CLASSES)
        else:
            raise ValueError(f'Unbekannte Fusion: {fusion}')
        self.last_gate = None           # (B, 2): Gewicht für [S2, S1] des letzten Batches

    def forward(self, x):
        f2 = self.enc_s2(x[:, :N_S2])
        f1 = self.enc_s1(x[:, N_S2:])
        both = torch.cat([f2, f1], dim=1)
        if self.fusion == 'concat':
            return self.fc(both)
        w = torch.softmax(self.gate(both), dim=1)
        self.last_gate = w.detach()
        return self.fc(w[:, 0:1] * f2 + w[:, 1:2] * f1)


def build_model(modalities, fusion='early', init_conv1=True, dropout=0.0):
    modalities = tuple(modalities)
    if fusion == 'early':
        in_channels = N_S2 * ('s2' in modalities) + 2 * ('s1' in modalities)
        m = resnet18_encoder(in_channels, RGB_IDX if 's2' in modalities else None, init_conv1, dropout)
        m.fc = nn.Linear(512, NUM_CLASSES)
        return m
    assert set(modalities) == {'s2', 's1'}, 'Dual-Encoder braucht S2 und S1'
    return DualEncoder(fusion, init_conv1, dropout)