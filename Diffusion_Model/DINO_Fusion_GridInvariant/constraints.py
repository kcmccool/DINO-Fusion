import torch
import numpy as np
from typing import Optional, List, Union


class DiffusionConstraint:
    """Base class for grid-invariant sequence constraints."""
    def __init__(self):
        pass

    def apply(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError


class ZeroMeanConstraint(DiffusionConstraint):
    """
    Enforces zero-mean across tokens for sequence inputs x of shape (B, N, D)
    or feature/token dimensions.
    """
    def __init__(self, dim: int = 1):
        """
        Args:
            dim (int): Dimension across which to compute mean (default: 1, sequence length N).
        """
        super().__init__()
        self.dim = dim

    def apply(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, N, D) -> mean: (B, 1, D)
        mean = x.mean(dim=self.dim, keepdim=True)
        return x - mean


class BorderZeroConstraint(DiffusionConstraint):
    """
    Sets specified boundary/land tokens to zero using a 1D boolean mask or index array.
    """
    def __init__(self, mask_path_or_tensor: Union[str, torch.Tensor]):
        super().__init__()
        if isinstance(mask_path_or_tensor, str):
            mask_arr = np.load(mask_path_or_tensor)
            self.mask = torch.tensor(mask_arr, dtype=torch.bool)
        else:
            self.mask = mask_path_or_tensor.to(torch.bool)

    def apply(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) token tensor.
        """
        if self.mask.device != x.device:
            self.mask = self.mask.to(x.device)
            
        # x[:, mask_indices, :] = 0.0
        x[:, self.mask, :] = 0.0
        return x


class GradientZeroMeanConstraint(DiffusionConstraint):
    """
    Grid-invariant version of interior gradient/mean relaxation constraint.
    Operates on a subset of token indices corresponding to interior spatial regions.
    """
    def __init__(self, beta: float = 0.001, dim: int = 1):
        super().__init__()
        self.beta = beta
        self.dim = dim

    def apply(
        self, 
        x: torch.Tensor, 
        t: Optional[torch.Tensor] = None, 
        interior_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, N, D)
            t: Timestep tensor
            interior_mask: Boolean tensor of shape (N,) indicating interior tokens
        """
        beta = self.get_beta(t) if t is not None else self.beta

        if interior_mask is not None:
            if interior_mask.device != x.device:
                interior_mask = interior_mask.to(x.device)
            # Gather interior tokens: (B, N_interior, D)
            interior_tokens = x[:, interior_mask, :]
            grad = interior_tokens.mean(dim=self.dim, keepdim=True)
            x[:, interior_mask, :] -= beta * grad
        else:
            grad = x.mean(dim=self.dim, keepdim=True)
            x -= beta * grad

        return x

    def get_beta(self, t: torch.Tensor, k: float = 20.0, l: float = 40.0) -> torch.Tensor:
        # t can be scalar or tensor
        return self.beta + l * self.beta * torch.exp((1.0 - t / 1000.0) * k - k)