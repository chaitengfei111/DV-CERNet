import torch
from torch import nn
import torch.nn.functional as F


def _groups(channels):
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels), nn.GELU())
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.block(x) + self.skip(x)


class ReliabilityBoundaryUnit(nn.Module):
    """RBU layer retained for archived experiments; not instantiated by baseline RABNet."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 4)
        self.reliability = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(hidden), hidden), nn.GELU(), nn.Conv2d(hidden, 1, 1))
        self.detail = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(_groups(channels), channels), nn.GELU())
        self.boundary = nn.Conv2d(channels, 1, 1)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        unreliability = torch.sigmoid(self.reliability(x))
        refined = x + self.scale * unreliability * self.detail(x)
        return refined, self.boundary(refined), unreliability


class RABNet(nn.Module):
    """U-shaped convolutional segmentation baseline without the RBU module."""
    def __init__(self, input_channels=3, num_classes=1, channels=(16, 24, 32, 48), contrastive_dim=0):
        super().__init__()
        if num_classes != 1:
            raise ValueError("RABNet currently supports binary segmentation.")
        c1, c2, c3, c4 = channels
        self.enc1, self.enc2 = ResidualConvBlock(input_channels, c1), ResidualConvBlock(c1, c2)
        self.enc3, self.enc4 = ResidualConvBlock(c2, c3), ResidualConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.dec3, self.dec2 = ResidualConvBlock(c4 + c3, c3), ResidualConvBlock(c3 + c2, c2)
        self.dec1 = ResidualConvBlock(c2 + c1, c1)
        self.mask_head = nn.Conv2d(c1, 1, 1)
        self.projection_head = (nn.Sequential(
            nn.Conv2d(c3, c3, 1), nn.ReLU(inplace=True),
            nn.Conv2d(c3, contrastive_dim, 1)) if contrastive_dim > 0 else None)

    def forward(self, x, return_features=False):
        size = x.shape[-2:]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        up = lambda value, ref: F.interpolate(value, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat((up(e4, e3), e3), dim=1))
        d2 = self.dec2(torch.cat((up(d3, e2), e2), dim=1))
        d1 = self.dec1(torch.cat((up(d2, e1), e1), dim=1))
        # Baseline segmentation path: no RBU, boundary head, or reliability head.
        mask_logits = self.mask_head(d1)
        if mask_logits.shape[-2:] != size:
            mask_logits = F.interpolate(mask_logits, size=size, mode="bilinear", align_corners=False)
        output = {"mask": torch.sigmoid(mask_logits), "mask_logits": mask_logits}
        if return_features:
            if self.projection_head is None:
                raise ValueError("Set contrastive_dim > 0 to request projected features")
            output["contrast_features"] = self.projection_head(d3)
        return output


# Legacy names for existing imports and saved models.
ConvBlock = ResidualConvBlock
