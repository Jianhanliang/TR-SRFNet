import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES


@LOSSES.register_module()
class TRSRFNetCrossEntropyLoss(nn.Module):
    loss_name = "loss_ce"

    def __init__(self, class_weight, loss_weight=1.0):
        super().__init__()
        self.register_buffer("class_weight", torch.tensor(class_weight))
        self.loss_weight = loss_weight

    def forward(self, logits, target, weight=None, ignore_index=255):
        if weight is not None:
            raise ValueError("TRSRFNetCrossEntropyLoss expects unsampled pixels")
        valid_count = (target != ignore_index).sum().clamp_min(1)
        total = F.cross_entropy(
            logits, target.long(), weight=self.class_weight.to(logits),
            ignore_index=ignore_index, reduction="sum",
        )
        return self.loss_weight * total / valid_count


@LOSSES.register_module()
class TRSRFNetDiceLoss(nn.Module):
    loss_name = "loss_dice"

    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, logits, target, weight=None, ignore_index=255):
        if weight is not None:
            raise ValueError("TRSRFNetDiceLoss expects unsampled pixels")
        valid = target != ignore_index
        safe_target = target.long().masked_fill(~valid, 0)
        mask = valid.unsqueeze(1)
        probability = logits.softmax(dim=1) * mask
        one_hot = F.one_hot(safe_target, num_classes=logits.shape[1])
        one_hot = one_hot.permute(0, 3, 1, 2).to(probability) * mask

        spatial_dims = (2, 3)
        intersection = (probability * one_hot).sum(dim=spatial_dims)
        squared_sum = (probability.square() + one_hot.square()).sum(
            dim=spatial_dims
        )
        per_image_per_class = 1 - (2 * intersection + 1) / (squared_sum + 1)
        return self.loss_weight * per_image_per_class.mean()
