import torch
import torch.nn as nn


def get_activation(name):
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name}")


class MyCNN(nn.Module):
    def __init__(self, filters=(32, 64, 128), activation="relu", dropout=0.5):
        super().__init__()
        f1, f2, f3 = filters
        act1 = get_activation(activation)
        act2 = get_activation(activation)
        act3 = get_activation(activation)
        act4 = get_activation(activation)

        self.features = nn.Sequential(
            nn.Conv2d(3, f1, kernel_size=3, padding=1),
            nn.BatchNorm2d(f1),
            act1,
            nn.MaxPool2d(2),

            nn.Conv2d(f1, f2, kernel_size=3, padding=1),
            nn.BatchNorm2d(f2),
            act2,
            nn.MaxPool2d(2),

            nn.Conv2d(f2, f3, kernel_size=3, padding=1),
            nn.BatchNorm2d(f3),
            act3,
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(f3 * 4 * 4, 256),
            act4,
            nn.Dropout(dropout),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)