import math
import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )
        self.dim = dim

    def forward(self, timesteps):
        half = self.dim // 2
        exponents = torch.arange(half, device=timesteps.device, dtype=torch.float32)
        exponents = exponents * (-math.log(10000.0) / (half - 1))
        angles = timesteps.float().unsqueeze(1) * torch.exp(exponents).unsqueeze(0)
        embeddings = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
        return self.net(embeddings)


class ResidualDiffusionUNet(nn.Module):
    def __init__(self, channels: int = 32, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.time = TimeEmbedding(64)
        self.entry = nn.Conv2d(6, channels, 3, padding=1)
        self.down1 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(channels, channels, 3, padding=1))
        self.down2 = nn.Sequential(nn.Conv2d(channels, channels * 2, 3, 2, 1), nn.SiLU(),
                                   nn.Conv2d(channels * 2, channels * 2, 3, padding=1))
        self.mid = nn.Sequential(nn.Conv2d(channels * 2, channels * 2, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels * 2, channels * 2, 3, padding=1))
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                nn.Conv2d(channels * 2, channels, 3, padding=1), nn.SiLU())
        self.exit = nn.Sequential(nn.Conv2d(channels * 2, channels, 3, padding=1),
                                  nn.SiLU(), nn.Conv2d(channels, 3, 1))
        self.time_proj = nn.Linear(64, channels)

    def forward(self, noisy_hr, lr, timestep):
        lr_up = nn.functional.interpolate(lr, size=noisy_hr.shape[-2:], mode="bicubic", align_corners=False)
        x = torch.cat([noisy_hr, lr_up], dim=1)
        x = self.entry(x)
        x = x + self.time_proj(self.time(timestep))[:, :, None, None]
        d1 = self.down1(x)
        d2 = self.down2(d1)
        m = self.mid(d2)
        u = self.up(m)
        u = torch.cat([u, d1], dim=1)
        return self.exit(u)
