import torch
from torch import nn
import torch.nn.functional as F
from models.dv_cernet_backbone import _groups

class RGBR(nn.Module):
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
        # Preserve baseline RBU scaling; Directional Context is the only ablation change.
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        unreliability = torch.sigmoid(self.reliability(x))
        refined = x + self.scale * unreliability * self.detail(x)
        return refined, self.boundary(refined), unreliability


class DMSCEDirectionalFusion(nn.Module):
    """Four directional local context paths with reliability-aware fusion.

    The directional idea is independent of VisionHOPE's SRNL implementation and
    uses only portable PyTorch operators for reproducible training and inference.
    """
    def __init__(self, channels):
        super().__init__()
        self.horizontal = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels, bias=False)
        self.vertical = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels, bias=False)
        self.mix = nn.Conv2d(channels * 4, channels, 1, bias=False)
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.gate = nn.Sequential(nn.Conv2d(channels, max(channels // 4, 4), 1), nn.GELU(), nn.Conv2d(max(channels // 4, 4), 1, 1))
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-3))

    def forward(self, x):
        horizontal = self.horizontal(x)
        vertical = self.vertical(x)
        horizontal_reverse = self.horizontal(torch.flip(x, (-1,)))
        horizontal_reverse = torch.flip(horizontal_reverse, (-1,))
        vertical_reverse = self.vertical(torch.flip(x, (-2,)))
        vertical_reverse = torch.flip(vertical_reverse, (-2,))
        directional = self.norm(self.mix(torch.cat((horizontal, horizontal_reverse, vertical, vertical_reverse), dim=1)))
        unreliability = torch.sigmoid(self.gate(x))
        return x + self.scale * unreliability * F.gelu(directional)
