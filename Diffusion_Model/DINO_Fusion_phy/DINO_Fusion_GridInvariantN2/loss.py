# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DynamicMaskedLoss(nn.Module):
    """
    Multi-task depth-weighted loss for grid-invariant ocean models with 
    homoscedastic uncertainty weighting balancing diffusion noise and auxiliary N^2 prediction.
    """
    def __init__(self, d0_norm: float = 0.1175587, w_floor: float = 0.10, eps: float = 1e-8):
        super().__init__()
        self.d0_norm = d0_norm
        self.w_floor = w_floor
        self.eps = eps

        # Learnable log-variance parameters for homoscedastic uncertainty weighting
        self.log_var_diff = nn.Parameter(torch.tensor(0.0))
        self.log_var_n2 = nn.Parameter(torch.tensor(0.0))

    def set_d0_norm(self, new_d0_norm: float):
        """Update d0_norm during training epochs."""
        self.d0_norm = new_d0_norm

    def forward(
        self,
        pred_noise: torch.Tensor,
        target_noise: torch.Tensor,
        pred_n2: torch.Tensor,
        target_n2: torch.Tensor,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pred_noise.shape != target_noise.shape:
            pred_noise = pred_noise.view_as(target_noise)

        # 1. Depth weights calculation based on normalized depth z_norm (4th channel of coords)
        z_norm = coords[..., 3:4]
        exp_weights = torch.exp(-z_norm / self.d0_norm)
        depth_weights = (1.0 - self.w_floor) * exp_weights + self.w_floor

        # 2. Diffusion Noise Loss Component
        raw_sq_err_diff = (pred_noise - target_noise) ** 2
        depth_weights_diff = (
            depth_weights.expand(-1, -1, raw_sq_err_diff.shape[-1])
            if raw_sq_err_diff.ndim == 3 and depth_weights.ndim == 3 and raw_sq_err_diff.shape[-1] != depth_weights.shape[-1]
            else depth_weights
        )
        weighted_sq_err_diff = raw_sq_err_diff * depth_weights_diff

        if mask is not None:
            mask_diff = mask.unsqueeze(-1) if mask.dim() < weighted_sq_err_diff.dim() else mask
            mask_float_diff = mask_diff.float()
            weighted_sq_err_diff = weighted_sq_err_diff * mask_float_diff
            depth_weights_diff = depth_weights_diff * mask_float_diff

        total_weight_diff = depth_weights_diff.sum()
        loss_diff = weighted_sq_err_diff.sum() / total_weight_diff if total_weight_diff > self.eps else pred_noise.sum() * 0.0

        # 3. Auxiliary N^2 Stratification Loss Component
        raw_sq_err_n2 = (pred_n2 - target_n2) ** 2
        weighted_sq_err_n2 = raw_sq_err_n2 * depth_weights

        if mask is not None:
            mask_float_n2 = mask.float().unsqueeze(-1) if mask.dim() < weighted_sq_err_n2.dim() else mask.float()
            weighted_sq_err_n2 = weighted_sq_err_n2 * mask_float_n2
            depth_weights_n2 = depth_weights * mask_float_n2
        else:
            depth_weights_n2 = depth_weights

        total_weight_n2 = depth_weights_n2.sum()
        loss_n2 = weighted_sq_err_n2.sum() / total_weight_n2 if total_weight_n2 > self.eps else pred_n2.sum() * 0.0

        # 4. Combine losses using homoscedastic uncertainty weighting
        precision_diff = torch.exp(-self.log_var_diff)
        precision_n2 = torch.exp(-self.log_var_n2)

        total_loss = (
            0.5 * precision_diff * loss_diff + 0.5 * self.log_var_diff +
            0.5 * precision_n2 * loss_n2 + 0.5 * self.log_var_n2
        )

        return total_loss


class DynamicMaskedLossOld(nn.Module):
    """
    Grid-invariant loss with SAMUDRA-style ocean land/wet masking 
    and dynamic inverse-variance channel weighting.
    """
    def __init__(self, num_channels: int = 32, loss_type: str = "mse", alpha: float = 0.9):
        super().__init__()
        self.num_channels = num_channels
        self.loss_type = loss_type
        self.alpha = alpha
        self.register_buffer("running_variance", torch.ones(num_channels))

    def forward(self, pred: torch.Tensor, target: torch.Tensor, ocean_mask: torch.Tensor = None) -> torch.Tensor:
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
            with torch.no_grad():
                batch_var = torch.var(target, dim=(0, 1))
                batch_var = torch.clamp(batch_var, min=1e-6)
                self.running_variance.copy_(
                    self.alpha * self.running_variance + (1 - self.alpha) * batch_var
                )

        weighted_loss = raw_channel_loss / self.running_variance
        return torch.mean(weighted_loss)