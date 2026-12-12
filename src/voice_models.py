"""Voice deepfake models shared by notebook 03 (training, verbatim copy) and the Streamlit app (inference)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MAudioCNN(nn.Module):
    """Small 4-block CNN on per-sample CMVN Log-Mel `(B, 1, 80, 400)`: FakeAVCeleb-only baseline."""

    def __init__(self):
        super().__init__()

        def bloc(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(bloc(1, 32), bloc(32, 64), bloc(64, 128), bloc(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(256, 1)

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.features(x)).flatten(1))).squeeze(1)


class Wav2Vec2Deepfake(nn.Module):
    """Wav2Vec 2.0 encoder + mean pooling + linear head on per-window CMVN waveforms `(B, T)` at 16 kHz."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(encoder.config.hidden_size, 1))

    def forward(self, wav):
        hs = self.encoder(wav).last_hidden_state
        return self.head(hs.mean(dim=1)).squeeze(1)
