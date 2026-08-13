# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn as nn
from typing import Optional


class DynamicMaskedLoss(nn.Module):
    """
    Depth-weighted MSE loss for grid-invariant ocean models
    with a minimum weight floor and dynamic d0 curriculum support.
    """
    def __init__(self, d0_norm: float = 0.1175587, w_floor: float = 0.10, eps: float = 1e-8):
        super().__init__()
        self.d0_norm = d0_norm
        self.w_floor = w_floor
        self.eps = eps

    def set_d0_norm(self, new_d0_norm: float):
        """Update d0_norm during training epochs."""
        self.d0_norm = new_d0_norm

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pred.shape != target.shape:
            pred = pred.view_as(target)

        # 1. Raw squared error
        raw_sq_err = (pred - target) ** 2

        # 2. Normalized depth coordinate z_norm (4th channel)
        z_norm = coords[..., 3:4]

        # 3. Compute depth weights with a floor constraint
        exp_weights = torch.exp(-z_norm / self.d0_norm)
        depth_weights = (1.0 - self.w_floor) * exp_weights + self.w_floor

        # 4. Apply weighting
        weighted_sq_err = raw_sq_err * depth_weights

        # 5. Apply optional mask
        if mask is not None:
            if mask.dim() < weighted_sq_err.dim():
                mask = mask.unsqueeze(-1)
            mask_float = mask.float()
            weighted_sq_err = weighted_sq_err * mask_float
            depth_weights = depth_weights * mask_float

        # 6. Normalized reduction
        total_weight = depth_weights.sum()

        if total_weight > self.eps:
            return weighted_sq_err.sum() / total_weight
        else:
            return pred.sum() * 0.0
        
class DynamicMaskedLossOld(nn.Module):
    """
    Grid-invariant loss with SAMUDRA-style ocean land/wet masking 
    and dynamic inverse-variance channel weighting.
    """
    def __init__(self, num_channels: int = 71, loss_type: str = "mse", alpha: float = 0.9):
        super().__init__()
        self.num_channels = num_channels
        self.loss_type = loss_type
        self.alpha = alpha
        self.register_buffer("running_variance", torch.ones(num_channels))

    def forward(self, pred: torch.Tensor, target: torch.Tensor, ocean_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            pred: [Batch, Tokens, Channels]
            target: [Batch, Tokens, Channels]
            ocean_mask: Optional boolean tensor [Tokens] or [Batch, Tokens]
        """
        if ocean_mask is not None:
            if ocean_mask.dim() == 1:
                ocean_mask = ocean_mask.unsqueeze(0).unsqueeze(-1)
            elif ocean_mask.dim() == 2:
                ocean_mask = ocean_mask.unsqueeze(-1)
                
            pred = pred * ocean_mask
            target = target * ocean_mask

        if self.loss_type == "mse":
            raw_errors = (pred - target) ** 2
        else:
            raw_errors = torch.abs(pred - target)

        raw_channel_loss = torch.mean(raw_errors, dim=(0, 1))

        if self.training:
            with torch.no_grade():
                batch_var = torch.var(target, dim=(0, 1))
                batch_var = torch.clamp(batch_var, min=1e-6)
                self.running_variance.copy_(
                    self.alpha * self.running_variance + (1 - self.alpha) * batch_var
                )

        weighted_loss = raw_channel_loss / self.running_variance
        return torch.mean(weighted_loss)