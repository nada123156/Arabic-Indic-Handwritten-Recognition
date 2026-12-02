"""
digit_cnn.py - the architecture of Member 1's Custom CNN, copied EXACTLY from her notebook cell
(class DigitCNN). It is needed so we can load her saved weights (cnn_best.pt).
Input: 1x28x28 image normalised with mean 0.5 / std 0.5.  Output: 10 class scores (digits 0-9).
"""
import torch.nn as nn


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(128 * 3 * 3, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))
