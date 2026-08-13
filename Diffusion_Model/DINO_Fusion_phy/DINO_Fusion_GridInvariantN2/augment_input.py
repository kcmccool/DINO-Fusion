import torch
from typing import Tuple


def _ensure_2d_grid(lat: torch.Tensor, lon: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if lat.ndim == 1 and lon.ndim == 1:
        return torch.meshgrid(lat, lon, indexing="ij")
    if lat.ndim == 2 and lon.ndim == 2:
        return lat, lon
    raise ValueError("lat and lon must be either both 1D or both 2D tensors")


def make_4d_coordinate_grid(
    lat: torch.Tensor,
    lon: torch.Tensor,
    depth: torch.Tensor,
    normalize_depth: bool = False,
) -> torch.Tensor:
    """Build continuous 4D coordinates for grid-invariant ocean field tokens."""
    lat_grid, lon_grid = _ensure_2d_grid(lat, lon)

    lat_rad = torch.deg2rad(lat_grid)
    lon_rad = torch.deg2rad(lon_grid)

    x = torch.cos(lat_rad) * torch.cos(lon_rad)
    y = torch.cos(lat_rad) * torch.sin(lon_rad)
    z_sphere = torch.sin(lat_rad)

    depth = depth.reshape(-1, 1, 1).float()
    if normalize_depth:
        if depth.numel() > 1 and depth.std().item() > 1e-8:
            depth = (depth - depth.mean()) / (depth.std() + 1e-6)
        else:
            depth = depth - depth.mean()

    x = x.unsqueeze(0).expand(depth.shape[0], -1, -1)
    y = y.unsqueeze(0).expand(depth.shape[0], -1, -1)
    z_sphere = z_sphere.unsqueeze(0).expand(depth.shape[0], -1, -1)
    depth = depth.expand(-1, x.shape[1], x.shape[2])

    coords_4d = torch.stack([x, y, z_sphere, depth], dim=-1)
    return coords_4d.reshape(-1, 4)


def make_3d_coordinate_grid(lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    """Build 3D Cartesian coordinates for latitude/longitude grids."""
    lat_grid, lon_grid = _ensure_2d_grid(lat, lon)
    lat_rad = torch.deg2rad(lat_grid)
    lon_rad = torch.deg2rad(lon_grid)

    x = torch.cos(lat_rad) * torch.cos(lon_rad)
    y = torch.cos(lat_rad) * torch.sin(lon_rad)
    z_sphere = torch.sin(lat_rad)

    return torch.stack([x, y, z_sphere], dim=-1)
