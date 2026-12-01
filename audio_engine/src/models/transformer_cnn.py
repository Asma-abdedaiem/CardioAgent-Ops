"""CNN front-end + small Transformer on raw waveform."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.classical import evaluate   # shared window + recording metrics


class TransformerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=64, stride=8, padding=28),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=16, stride=4, padding=6),
            nn.BatchNorm1d(64), nn.ReLU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128,
            dropout=0.1, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 2),
        )

    def forward(self, x):                    # (B, 1, T)
        h = self.frontend(x)                 # (B, 64, T')
        h = h.transpose(1, 2)                # (B, T', 64)
        h = self.transformer(h)
        h = h.transpose(1, 2)
        return self.classifier(h)


def train_transformer_cnn(X_train, y_train, X_test, y_test, rec_test,
                          epochs: int = 10) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerCNN().to(device)

    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * counts), device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=16, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=16, shuffle=False,   # keep the order: rec_test is aligned with it
    )

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    preds, probs, trues = [], [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(device)).cpu()
            preds.append(logits.argmax(1).numpy())
            probs.append(torch.softmax(logits, dim=1)[:, 1].numpy())   # column 1 = abnormal
            trues.append(yb.numpy())
    return evaluate(np.concatenate(trues), np.concatenate(preds),
                    np.concatenate(probs), rec_test)