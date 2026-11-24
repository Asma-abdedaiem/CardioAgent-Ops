"""Lightweight residual network (ResNet-style transfer stand-in)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.classical import _metrics


from torchvision.models import resnet18, ResNet18_Weights

class ResNetTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.net.fc = nn.Linear(512, 2)

    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1))





def train_resnet_transfer(X_train, y_train, X_test, y_test, epochs: int = 12) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetTransfer().to(device)

    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * counts), device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=32, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=32, shuffle=False,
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
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            pred = model(xb.to(device)).argmax(1).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())
    return _metrics(np.concatenate(trues), np.concatenate(preds))