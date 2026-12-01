"""Custom CNN on Mel spectrograms."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from models.classical import evaluate   # shared window + recording metrics


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_custom_cnn(
    X_train, y_train, X_test, y_test, rec_test,
    epochs: int = 12,
    lr: float = 1e-3,
    batch_size: int = 32,
    abnormal_weight_factor: float = 1.0,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomCNN().to(device)

    counts = np.bincount(y_train, minlength=2).astype(np.float32)

    weights = counts.sum() / (2.0 * counts)

    # Give the abnormal class additional importance.
    weights[1] *= abnormal_weight_factor

    # Keep the average weight equal to 1.
    weights /= weights.mean()

    weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=32, shuffle=False,   # keep the order: rec_test is aligned with it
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