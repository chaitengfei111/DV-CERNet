"""Deep region supervision plus a conservatively weighted boundary objective."""
import torch
from torch.nn import functional as F
from models.dv_cernet_base_loss import BceDiceLoss, boundary_target


class StrongerLoss(BceDiceLoss):
    def __init__(self, auxiliary_weight=0.2, boundary_weight=0.05,
                 rbu_boundary_weight=0.15, reliability_weight=0.03):
        super().__init__()
        weights = (auxiliary_weight, boundary_weight, rbu_boundary_weight, reliability_weight)
        if any(weight < 0 for weight in weights):
            raise ValueError('Loss weights must be nonnegative')
        self.auxiliary_weight = auxiliary_weight
        self.boundary_weight = boundary_weight
        self.rbu_boundary_weight = rbu_boundary_weight
        self.reliability_weight = reliability_weight

    def compute_components(self, outputs, target):
        parts = super().compute_components(outputs, target)
        if 'aux_logits' in outputs and self.auxiliary_weight > 0:
            auxiliary = torch.stack([super(StrongerLoss, self).compute_components(
                {'mask_logits': logits}, target)['total'] for logits in outputs['aux_logits']]).mean()
            parts['auxiliary'] = auxiliary
            parts['total'] = parts['total'] + self.auxiliary_weight * auxiliary
        if 'boundary_logits' in outputs and self.boundary_weight > 0:
            edge = boundary_target(target.float(), radius=2)
            positive = edge.sum()
            negative = edge.numel() - positive
            positive_weight = (negative / positive.clamp_min(1)).clamp(1, 10)
            boundary = F.binary_cross_entropy_with_logits(
                outputs['boundary_logits'].float(), edge, pos_weight=positive_weight)
            parts['boundary'] = boundary
            parts['total'] = parts['total'] + self.boundary_weight * boundary
        if 'rbu_boundary_logits' in outputs and (self.rbu_boundary_weight > 0 or self.reliability_weight > 0):
            # Reproduce 3.2 targets/weights, in FP32 outside autocast.
            with torch.autocast(device_type=target.device.type, enabled=False):
                edge = boundary_target(target.float(), radius=2)
                if self.rbu_boundary_weight > 0:
                    rbu_boundary = F.binary_cross_entropy_with_logits(
                        outputs['rbu_boundary_logits'].float(), edge)
                    parts['rbu_boundary'] = rbu_boundary
                    parts['total'] = parts['total'] + self.rbu_boundary_weight * rbu_boundary
                if self.reliability_weight > 0:
                    probability = outputs['mask_logits'].float().sigmoid()
                    error = F.max_pool2d((probability.detach() - target.float()).abs(), 3, 1, 1)
                    reliability_target = torch.maximum(error, edge * 0.5)
                    reliability = F.binary_cross_entropy(
                        outputs['unreliability'].float().clamp(1e-5, 1 - 1e-5), reliability_target)
                    parts['reliability'] = reliability
                    parts['total'] = parts['total'] + self.reliability_weight * reliability
        return parts
