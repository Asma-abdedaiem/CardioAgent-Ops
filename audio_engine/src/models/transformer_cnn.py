import torch
import torch.nn as nn

class TransformerCNN(nn.Module):
    def __init__(self, n_mels=64, d_model=64, nhead=4, num_layers=2):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((n_mels // 4, 16))
        )

        self.proj = nn.Linear(64, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        # x: (batch, 1, n_mels, time)
        x = self.cnn(x)                    # (batch, 64, H, W)
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1)          # (batch, H, W, 64)
        x = x.reshape(b, h * w, c)         # (batch, seq, 64)
        x = self.proj(x)                   # (batch, seq, d_model)
        x = self.transformer(x)            # (batch, seq, d_model)
        x = x.mean(dim=1)                  # Global average pooling
        x = self.classifier(x)
        return x

def get_model():
    return TransformerCNN()