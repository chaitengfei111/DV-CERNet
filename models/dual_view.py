"""Training-only region contrast for spatially aligned binary segmentation views."""
import torch
from torch.nn import functional as F


def contrast_weight(epoch, maximum=0.05, warmup=20, ramp=20):
    if epoch <= warmup:
        return 0.0
    return maximum * min(1.0, (epoch - warmup) / max(1, ramp))


@torch.no_grad()
def region_masks(target, inner_radius=3, outer_radius=12):
    """Square morphological bands, radii in input pixels (not Euclidean distance).

    Explicit zero padding excludes the image frame from the eroded interior.
    Empty/full masks safely yield no foreground/background pair.
    """
    if not 1 <= inner_radius < outer_radius:
        raise ValueError("Require 1 <= inner_radius < outer_radius")
    mask = (target >= 0.5).float()
    padded = F.pad(mask, (inner_radius,) * 4, value=0)
    interior = -F.max_pool2d(-padded, 2 * inner_radius + 1, stride=1)
    near = F.max_pool2d(mask, 2 * inner_radius + 1, 1, inner_radius)
    far = F.max_pool2d(mask, 2 * outer_radius + 1, 1, outer_radius)
    return interior > 0.5, (far > 0.5) & (near < 0.5)


def _sample_features(feature, indices, image_size):
    height, width = image_size
    # Pixel-center coordinates compatible with align_corners=False.
    y = torch.div(indices, width, rounding_mode="floor")
    x = indices % width
    grid = torch.stack((2 * (x + 0.5) / width - 1,
                        2 * (y + 0.5) / height - 1), dim=-1)
    sampled = F.grid_sample(feature[None], grid[None, None],
                            mode="bilinear", padding_mode="border", align_corners=False)
    return F.normalize(sampled[0, :, 0].T, dim=-1)


def local_contrastive_loss(original, enhanced, target, samples=64,
                           temperature=0.1, inner_radius=3, outer_radius=12,
                           region_guided=True):
    """Same-location positives; opposite-class negatives within the same image.

    Operate in FP32, including under AMP. Only sampled feature vectors enter
    the similarity matrices. Neither cross-patient nor same-class negatives
    are used. A differentiable zero handles missing sampling regions.
    """
    if samples < 1 or temperature <= 0:
        raise ValueError("samples and temperature must be positive")
    original, enhanced = original.float(), enhanced.float()
    if region_guided:
        positive_region, negative_region = region_masks(target, inner_radius, outer_radius)
    else:
        positive_region = target >= 0.5
        negative_region = ~positive_region
    losses = []
    for batch_index in range(target.shape[0]):
        selected = []
        for region in (positive_region, negative_region):
            indices = region[batch_index, 0].flatten().nonzero(as_tuple=False).flatten()
            if indices.numel() == 0:
                break
            order = torch.randperm(indices.numel(), device=indices.device)[:samples]
            selected.append(indices[order])
        if len(selected) != 2:
            continue
        features = [[_sample_features(view[batch_index], ids, target.shape[-2:])
                     for ids in selected] for view in (original, enhanced)]
        for source, destination in ((0, 1), (1, 0)):
            for cls in (0, 1):
                anchor = features[source][cls]
                positive = features[destination][cls]
                negative = features[destination][1 - cls]
                pos = (anchor * positive).sum(-1, keepdim=True)
                logits = torch.cat((pos, anchor @ negative.T), dim=1) / temperature
                labels = torch.zeros(anchor.shape[0], dtype=torch.long, device=anchor.device)
                losses.append(F.cross_entropy(logits, labels))
    return torch.stack(losses).mean() if losses else (original.sum() + enhanced.sum()) * 0
