import torch
import torch.nn as nn

class MultimodalFusionNet(nn.Module):
    def __init__(self, in_liss=3, in_sar=2, out_channels=3, base=32):
        super().__init__()
        self.liss = nn.Sequential(
            nn.Conv2d(in_liss, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.sar = nn.Sequential(
            nn.Conv2d(in_sar, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(base * 2, base * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, liss_cloudy, sar=None):
        if sar is None:
            sar = torch.zeros(
                liss_cloudy.size(0), 2, liss_cloudy.size(2), liss_cloudy.size(3),
                device=liss_cloudy.device
            )
        x1 = self.liss(liss_cloudy)
        x2 = self.sar(sar)
        return self.fuse(torch.cat([x1, x2], dim=1))
