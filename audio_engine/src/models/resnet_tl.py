import torch
import torch.nn as nn
from torchvision import models

def get_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Mel spectrogram has 1 channel → change first layer
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    # Change the final layer for 2 classes
    model.fc = nn.Linear(model.fc.in_features, 2)

    return model