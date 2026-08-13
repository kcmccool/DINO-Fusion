# SPDX-License-Identifier: Apache-2.0
import os
import numpy as np
import pandas as pd
import torch

from ctx import GridContext
from base_config import GridInvariantTrainingConfig

def inspect_nemo_mapping():
    config = GridInvariantTrainingConfig()
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    infos_dir = os.path.join(data_dir, "infos")
    
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found at {data_dir}")
        return

    print("="*80)
    print("1. INSPECTING MESH MASK COORDINATES (mesh_mask.nc)")
    print("="*80)
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    print(f"Latitude tensor shape : {grid_ctx.lat.shape}")
    print(f"Longitude tensor shape: {grid_ctx.lon.shape}")
    print(f"Depths tensor shape   : {grid_ctx.depths.shape}")
    
    # Show top-left 5x5 sub-grid for latitude and longitude
    lat_snippet = grid_ctx.lat[:5, :5].numpy()
    lon_snippet = grid_ctx.lon[:5, :5].numpy()
    
    print("\nLatitude Sub-grid (Top-Left 5x5 from mesh_mask.nc):")
    print(pd.DataFrame(lat_snippet))
    print("\nLongitude Sub-grid (Top-Left 5x5 from mesh_mask.nc):")
    print(pd.DataFrame(lon_snippet))

    print("\n" + "="*80)
    print("2. INSPECTING RAW TRAINING DATA (.npy files) BEFORE MAPPING")
    print("="*80)
    
    # Locate an available sample file (e.g., sample 00000)
    sample_prefix = "00000"
    available_files = [f for f in os.listdir(data_dir) if f.startswith(sample_prefix) and f.endswith('.npy')]
    if not available_files:
        print(f"No sample files found with prefix {sample_prefix}!")
        return
        
    # Pick the first available variable (e.g., ssh, toce, or soce)
    target_var = available_files[0].split('.')[1]
    raw_arr_path = os.path.join(data_dir, f"{sample_prefix}.{target_var}.npy")
    mask_path = os.path.join(infos_dir, f"mask.{target_var}.npy")
    mean_path = os.path.join(infos_dir, f"mean.{target_var}.npy")
    std_path = os.path.join(infos_dir, f"std.{target_var}.npy")
    
    raw_arr = np.load(raw_arr_path)
    mask = np.load(mask_path)
    mean = np.load(mean_path)
    std = np.load(std_path)
    
    print(f"\nInspecting Variable: '{target_var}'")
    print(f"Raw array shape: {raw_arr.shape}")
    print(f"Mask shape     : {mask.shape}")
    
    # If 3D, slice the first depth level (index 0) for easy 2D tabular display
    if raw_arr.ndim == 3:
        raw_slice = raw_arr[0, :5, :5]
        mask_slice = mask[0, :5, :5]
    else:
        raw_slice = raw_arr[:5, :5]
        mask_slice = mask[:5, :5]
        
    print(f"\nRaw Data Values Snippet (Top-Left 5x5 of array):")
    print(pd.DataFrame(raw_slice))
    
    print(f"\nLand/Invalid Mask Snippet (True = Land/Ignored, False = Ocean/Valid):")
    print(pd.DataFrame(mask_slice))

    print("\n" + "="*80)
    print("3. INSPECTING MAPPED TOKEN DATAFRAME (After Alignment)")
    print("="*80)
    
    # Standardize array
    norm_arr = (raw_arr - mean) / (std + 1e-8)
    valid_indices = np.argwhere(~mask)  # Indices where mask is False (valid ocean)
    
    print(f"Total grid points available: {raw_arr.size}")
    print(f"Valid ocean points (tokens): {len(valid_indices)}")
    print(f"Masked out land points     : {raw_arr.size - len(valid_indices)}")
    
    # Construct a clean DataFrame preview of the first 10 valid tokens
    token_records = []
    for idx in valid_indices[:10]:
        if len(idx) == 3: # 3D field: (depth_idx, y, x)
            d, y, x = idx
            val = raw_arr[d, y, x]
            norm_val = norm_arr[d, y, x]
            lat_val = grid_ctx.lat[y, x].item()
            lon_val = grid_ctx.lon[y, x].item()
            depth_val = grid_ctx.depths[d].item() if grid_ctx.depths is not None else 0.0
            token_records.append({
                "Grid Y": y, "Grid X": x, "Depth Idx": d,
                "Latitude (°N)": round(lat_val, 4), "Longitude (°E)": round(lon_val, 4), "Depth (m)": round(depth_val, 1),
                "Raw Value": round(float(val), 4), "Normalized Value": round(float(norm_val), 4)
            })
        else: # 2D field: (y, x)
            y, x = idx
            val = raw_arr[y, x]
            norm_val = norm_arr[y, x]
            lat_val = grid_ctx.lat[y, x].item()
            lon_val = grid_ctx.lon[y, x].item()
            token_records.append({
                "Grid Y": y, "Grid X": x, "Depth Idx": 0,
                "Latitude (°N)": round(lat_val, 4), "Longitude (°E)": round(lon_val, 4), "Depth (m)": 0.0,
                "Raw Value": round(float(val), 4), "Normalized Value": round(float(norm_val), 4)
            })
            
    df_tokens = pd.DataFrame(token_records)
    print("\nFirst 10 Mapped Tokens (Tabular Result):")
    print(df_tokens.to_string(index=False))
    print("\n" + "="*80)
    print("Mapping Insight: Array indices [Y, X] directly look up latitude [Y, X] and longitude [Y, X]")
    print("from mesh_mask.nc, transforming raw 2D/3D grids into unstructured coordinate-bound tokens!")
    print("="*80)

if __name__ == "__main__":
    inspect_nemo_mapping()