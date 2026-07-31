"""U-Net original (Ronneberger et al., 2015) para segmentação binária.

ENCODER (Contração):
    Input: 512x512x1
    -> Conv2D(64) -> Conv2D(64) -> MaxPool
    -> Conv2D(128) -> Conv2D(128) -> MaxPool
    -> Conv2D(256) -> Conv2D(256) -> MaxPool
    -> Conv2D(512) -> Conv2D(512) -> MaxPool
    -> Conv2D(1024) -> Conv2D(1024)                 (bottleneck)

DECODER (Expansão) com Skip Connections:
    -> UpConv(512) + Skip -> Conv2D(512) -> Conv2D(512)
    -> UpConv(256) + Skip -> Conv2D(256) -> Conv2D(256)
    -> UpConv(128) + Skip -> Conv2D(128) -> Conv2D(128)
    -> UpConv(64)  + Skip -> Conv2D(64)  -> Conv2D(64)
    -> Conv2D(1, Sigmoid)

Output: máscara 512x512x1 (probabilidade).

Usamos convoluções com padding='same' (em vez das convoluções 'valid'
do paper original) para que a saída tenha exatamente a mesma resolução
da entrada, evitando crop-and-concat manual nas skip connections — opção
padrão em reimplementações modernas da U-Net.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Conv2D -> BatchNorm -> ReLU, duas vezes (bloco básico da U-Net)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 64):
        super().__init__()
        c1, c2, c3, c4, c5 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8, base_channels * 16

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = DoubleConv(c4, c5)

        # Decoder
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c5, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder + skip connections
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        b = self.bottleneck(self.pool(s4))

        d4 = self.dec4(torch.cat([self.up4(b), s4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))

        logits = self.out_conv(d1)
        return logits

    @torch.no_grad()
    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        probs = torch.sigmoid(self.forward(x))
        return (probs >= threshold).float()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = UNet()
    print(f"Parâmetros treináveis: {model.count_parameters():,}")
    dummy = torch.randn(1, 1, 512, 512)
    out = model(dummy)
    print("Saída (logits):", out.shape)
