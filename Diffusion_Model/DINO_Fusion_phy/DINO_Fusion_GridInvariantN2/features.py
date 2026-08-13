
import torch
import torch.nn.functional as F
from typing import Tuple, Optional


def compute_reference_density(depths: torch.Tensor) -> torch.Tensor:
    """Computes background reference density rho_ref(z) for DINO vertical levels."""
    rho_0 = 1026.0
    rho_2000 = 1035.0 # TO BE UPDATED-Check the ref density for max depth level and upadate
    max_d = depths.max().clamp(min=1.0)
    
    rho_ref = rho_0 + (rho_2000 - rho_0) * (depths / 2000.0).clamp(max=2.1)
    rho_ref = rho_ref + 2.0 * (depths / max_d) ** 2
    return rho_ref


def compute_density_and_n2(
    toce: torch.Tensor, 
    soce: torch.Tensor, 
    depths: torch.Tensor, 
    g: float = 9.81, 
    rho_0: float = 1026.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Implements DINO Equation of State (Eq. 2.6) and calculates Brunt-Vaisala frequency N^2.
    """
    device = toce.device
    D, H, W = toce.shape
    
    rho_ref_1d = compute_reference_density(depths).to(device)
    rho_ref = rho_ref_1d.view(D, 1, 1).expand(D, H, W)
    
    # DINO Table 2.1 Constants
    a_0 = 0.165
    b_0 = 0.76554
    C_b = 9.9e-3
    T_h = 2.47e-5
    
    z_3d = depths.view(D, 1, 1).expand(D, H, W)
    theta_a = toce - 10.0
    s_a = soce - 35.0
    
    thermal_term = (a_0 + 0.5 * C_b * theta_a) * theta_a
    thermobaric_term = T_h * z_3d * theta_a
    haline_term = b_0 * s_a
    
    density = rho_ref - thermal_term + thermobaric_term + haline_term
    
    # Compute N^2 using centered finite differences along depth (axis 0, positive downwards)
    d_rho = torch.zeros_like(density)
    if D > 2:
        dz_diff = depths[2:] - depths[:-2]
        dz_interior = dz_diff.view(-1, 1, 1).expand(D - 2, H, W).clamp(min=1.0)
        
        d_rho[1:-1] = (density[2:] - density[:-2]) / dz_interior
        
        dz_top = (depths[1] - depths[0]).clamp(min=1.0)
        d_rho[0] = (density[1] - density[0]) / dz_top
        
        dz_bot = (depths[-1] - depths[-2]).clamp(min=1.0)
        d_rho[-1] = (density[-1] - density[-2]) / dz_bot
    
    n2 = (g / rho_0) * d_rho
    
    invalid_mask = torch.isnan(toce) | torch.isnan(soce)
    density[invalid_mask] = float('nan')
    n2[invalid_mask] = float('nan')
    
    return density, n2


def extract_spatial_stencil(tensor: torch.Tensor, tmask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Extracts 6-point spatial neighbor stencil (±d, ±lat, ±lon) for a 3D tensor [D, H, W]
    using non-periodic padding (NaN boundaries) and enforcing NEMO tmask land exclusion.
    Returns tensor of shape [6, D, H, W].
    """
    device = tensor.device
    D, H, W = tensor.shape

    # 1. Pad tensor with NaN on all 6 sides using F.pad 
    # PyTorch 3D pad order: (W_left, W_right, H_top, H_bottom, D_front, D_back)
    padded = F.pad(tensor, (1, 1, 1, 1, 1, 1), mode='constant', value=float('nan'))

    # 2. Extract non-periodic neighbor slices (shape: [D, H, W])
    d_plus  = padded[:-2, 1:-1, 1:-1]   # Depth + 1 (down)
    d_minus = padded[2:, 1:-1, 1:-1]    # Depth - 1 (up)
    lat_plus  = padded[1:-1, :-2, 1:-1] # Lat + 1
    lat_minus = padded[1:-1, 2:, 1:-1]  # Lat - 1
    lon_plus  = padded[1:-1, 1:-1, :-2] # Lon + 1
    lon_minus = padded[1:-1, 1:-1, 2:]  # Lon - 1

    stencil = torch.stack([d_plus, d_minus, lat_plus, lat_minus, lon_plus, lon_minus], dim=0)

    # 3. Apply NEMO land/ocean tmask if available to invalidate land neighbors
    if tmask is not None:
        tmask_float = tmask.float().to(device)
        if tmask_float.ndim == 2:
            tmask_float = tmask_float.unsqueeze(0).expand(D, H, W)

        tmask_padded = F.pad(tmask_float, (1, 1, 1, 1, 1, 1), mode='constant', value=0.0)

        d_mask_p  = tmask_padded[:-2, 1:-1, 1:-1]
        d_mask_m  = tmask_padded[2:, 1:-1, 1:-1]
        lat_mask_p = tmask_padded[1:-1, :-2, 1:-1]
        lat_mask_m = tmask_padded[1:-1, 2:, 1:-1]
        lon_mask_p = tmask_padded[1:-1, 1:-1, :-2]
        lon_mask_m = tmask_padded[1:-1, 1:-1, 2:]

        mask_stack = torch.stack([d_mask_p, d_mask_m, lat_mask_p, lat_mask_m, lon_mask_p, lon_mask_m], dim=0)
        
        # Invalidate neighbors that fall on land (tmask == 0) or outside domain boundaries
        land_or_boundary_mask = (mask_stack == 0.0) | torch.isnan(stencil)
        stencil[land_or_boundary_mask] = 0.0

    return stencil


def build_metadata_tensors(grid_ctx) -> torch.Tensor:
    """
    Constructs grid & vertical metadata features:
    [e1t (dx), e2t (dy), e3t (dz), absolute_depth z, rho_ref(z), normalized_depth]
    Returns tensor of shape [6, D, H, W]
    """
    D, H, W = grid_ctx.shape
    device = grid_ctx.lat.device
    
    depths = grid_ctx.depths.to(device)
    max_depth = depths.max().clamp(min=1.0)
    
    z_3d = depths.view(D, 1, 1).expand(D, H, W)
    z_norm = z_3d / max_depth
    rho_ref = compute_reference_density(depths).view(D, 1, 1).expand(D, H, W)
    
    dx = grid_ctx.e1t.unsqueeze(0).expand(D, H, W) if grid_ctx.e1t is not None else torch.full((D, H, W), 27750.0, device=device)
    dy = grid_ctx.e2t.unsqueeze(0).expand(D, H, W) if grid_ctx.e2t is not None else torch.full((D, H, W), 27750.0, device=device)
    
    if grid_ctx.e3t is not None:
        dz = grid_ctx.e3t if grid_ctx.e3t.ndim == 3 else grid_ctx.e3t.view(D, 1, 1).expand(D, H, W)
    else:
        dz = torch.full((D, H, W), 15.0, device=device)

    metadata = torch.stack([dx, dy, dz, z_3d, rho_ref, z_norm], dim=0)
    return metadata


def construct_ocean_feature_tensor(toce: torch.Tensor, soce: torch.Tensor, grid_ctx) -> torch.Tensor:
    """Assembles the complete 32-dimensional DINO-Adapted Feature Blueprint per grid point. Output: [32, D, H, W]"""
    device = toce.device
    depths = grid_ctx.depths.to(device)
    D, H, W = toce.shape
    tmask = grid_ctx.tmask.to(device) if grid_ctx.tmask is not None else None
    
    # 1. Local State (3 features: Toce, Soce, Diagnostic N^2)
    density, n2 = compute_density_and_n2(toce, soce, depths)
    local_state = torch.stack([toce, soce, n2], dim=0) # [3, D, H, W]
    
    # 2. Spatial Stencil for Toce (6), Soce (6), and N^2 (6) = 18 features (with land/boundary masking)
    toce_stencil = extract_spatial_stencil(toce, tmask=tmask)
    soce_stencil = extract_spatial_stencil(soce, tmask=tmask)
    n2_stencil = extract_spatial_stencil(n2, tmask=tmask)
    spatial_stencil = torch.cat([toce_stencil, soce_stencil, n2_stencil], dim=0) # [18, D, H, W]
    
    # 3. Grid & Vertical Metadata (6 features: dx, dy, dz, z, rho_ref, z_norm)
    metadata = build_metadata_tensors(grid_ctx) # [6, D, H, W]
    
    # 4. Geometric Embeddings (5 features: x, y, z_sphere, lat_norm, lon_norm)
    lat_rad = torch.deg2rad(grid_ctx.lat.to(device))
    lon_rad = torch.deg2rad(grid_ctx.lon.to(device))
    
    x_sphere = torch.cos(lat_rad) * torch.cos(lon_rad)
    y_sphere = torch.cos(lat_rad) * torch.sin(lon_rad)
    z_sphere = torch.sin(lat_rad)
    
    x_3d = x_sphere.unsqueeze(0).expand(D, H, W)
    y_3d = y_sphere.unsqueeze(0).expand(D, H, W)
    z_s3d = z_sphere.unsqueeze(0).expand(D, H, W)
    
    lat_norm = grid_ctx.lat.to(device).unsqueeze(0).expand(D, H, W) / 90.0
    lon_norm = grid_ctx.lon.to(device).unsqueeze(0).expand(D, H, W) / 180.0
    
    geometric = torch.stack([x_3d, y_3d, z_s3d, lat_norm, lon_norm], dim=0) # [5, D, H, W]
    
    # Total channels: 3 + 18 + 6 + 5 = 32
    full_tensor = torch.cat([local_state, spatial_stencil, metadata, geometric], dim=0)
    return full_tensor