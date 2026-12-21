"""Autoencoder anomaly detector (Phase 2).

The Random Forest only knows the attack classes it was trained on. A brand-new
(zero-day) attack is usually mislabelled as one of them, often as BENIGN. The
autoencoder is trained ONLY on normal traffic: it learns to reconstruct what
"normal" looks like, so anything it reconstructs badly is unusual, whatever
its label. Its reconstruction error is the anomaly score the RL agent sees.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "2")))


class FlowAutoencoder(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, 16), nn.ReLU(),
                                     nn.Linear(16, 6), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(6, 16), nn.ReLU(),
                                     nn.Linear(16, n_features))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AnomalyDetector:
    """Wraps preprocessing, the autoencoder and the alert threshold."""

    def __init__(self, epochs: int = 25, seed: int = 42):
        self.epochs, self.seed = epochs, seed

    def _prep(self, X):
        Z = np.log1p(np.clip(X, 0, None))
        return ((Z - self.mu) / self.sd).astype(np.float32)

    def fit(self, X_benign: np.ndarray):
        torch.manual_seed(self.seed)
        Z = np.log1p(np.clip(X_benign, 0, None))
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        data = torch.from_numpy(self._prep(X_benign))
        self.net = FlowAutoencoder(data.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=2e-3)
        for _ in range(self.epochs):
            perm = torch.randperm(len(data))
            for i in range(0, len(data), 512):
                batch = data[perm[i:i + 512]]
                loss = ((self.net(batch) - batch) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        # alert threshold: 99th percentile of normal traffic's error
        self.threshold = float(np.percentile(self.raw_error(X_benign), 99))
        return self

    @torch.no_grad()
    def raw_error(self, X: np.ndarray) -> np.ndarray:
        z = torch.from_numpy(self._prep(X))
        return ((self.net(z) - z) ** 2).mean(1).numpy()

    def score(self, X: np.ndarray) -> np.ndarray:
        """0 = perfectly normal, 0.5 = at the alert threshold, 1 = 3x threshold+."""
        r = self.raw_error(X) / self.threshold
        return np.clip(np.log1p(r) / np.log1p(3.0), 0, 1).astype(np.float32)
