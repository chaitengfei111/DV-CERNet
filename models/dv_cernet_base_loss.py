import torch
from torch import nn
import torch.nn.functional as F


def boundary_target(mask, radius=2):
    dilated = F.max_pool2d(mask, 2 * radius + 1, stride=1, padding=radius)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, 2 * radius + 1, stride=1, padding=radius)
    return (dilated - eroded).clamp(0.0, 1.0)


class BceDiceLoss(nn.Module):
    """Baseline objective: foreground BCE plus per-image soft Dice only."""

    def forward(self, outputs, target):
        return self.compute_components(outputs, target)["total"]

    def compute_components(self, outputs, target):
        # Full-resolution Dice reductions can overflow FP16 even when individual
        # probabilities are finite (e.g. a 256x256 foreground mask).
        logits = outputs["mask_logits"].float()
        target = target.float()
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        dims = (1, 2, 3)
        dice = 1 - ((2 * (probs * target).sum(dims) + 1) /
                    (probs.sum(dims) + target.sum(dims) + 1)).mean()
        components = {
            "bce": bce,
            "dice": dice,
        }
        components["total"] = bce + dice
        return components


# Backwards-compatible name; behavior is the RBU-free baseline objective.
RABLoss = BceDiceLoss
