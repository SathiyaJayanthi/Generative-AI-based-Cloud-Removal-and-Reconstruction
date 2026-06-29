import torch
import torch.nn as nn

class SimpleDenoiser(nn.Module):
    def __init__(self, channels=3, base=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)
