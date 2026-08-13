import os
from pathlib import Path
import numpy as np
import pandas as pd

def inspect_array_head_and_depths(file_path, var_name):
    """
    Inspects the actual numerical head, depth-level statistics, 
    and structural breakdown of a given .npy ocean data file using pandas-style formatting.
    """
    try:
        arr = np.load(file_path)
        print(f"\n    [Detailed Data Inspection: {file_path.name}]")
        print(f"      • Full Array Shape: {arr.shape}")
        
        # Handle 2D vs 3D structure
        if arr.ndim == 2:
            print(f"      • Type: 2D Surface Field (e.g., SSH)")
            print(f"      • Head Values (Top-Left 5x5 window formatted as DataFrame):")
            df_head = pd.DataFrame(arr[:5, :5])
            print(df_head.to_string())
            
        elif arr.ndim == 3:
            num_depths = arr.shape[0]
            print(f"      • Type: 3D Subsurface Field (e.g., {var_name.upper()} with {num_depths} depth levels)")
            print(f"      • Head Values at Surface (Depth index 0, Top-Left 5x5 DataFrame):")
            print(pd.DataFrame(arr[0, :5, :5]).to_string())
            print(f"      • Head Values at Deepest Level (Depth index {num_depths-1}, Top-Left 5x5 DataFrame):")
            print(pd.DataFrame(arr[-1, :5, :5]).to_string())
            
            # Inspect depth-wise variance/mean to identify seabed or empty layers
            print(f"      • Depth-Level Breakdown (Checking for land-locked or empty slices):")
            for d in range(num_depths):
                slice_data = arr[d]
                valid_slice = slice_data[~np.isnan(slice_data)]
                if valid_slice.size == 0:
                    print(f"          - Level {d:2d}: 100% NaN / Land (Completely empty)")
                else:
                    print(f"          - Level {d:2d}: Min={valid_slice.min():.2f}, Max={valid_slice.max():.2f}, Mean={valid_slice.mean():.2f}, Valid Count={valid_slice.size}")
                    
    except Exception as e:
        print(f"      • Error inspecting array contents: {e}")

def inspect_dino_dataset(data_dir):
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"Error: Data directory not found at {data_path}")
        return

    print(f"=" * 60)
    print(f"INSPECTING DATASET: {data_path.name}")
    print(f"=" * 60)
    
    # Find all .npy files
    npy_files = list(data_path.glob("*.npy"))
    print(f"Total .npy files found: {len(npy_files)}")

    # Group files by variables
    variables = ["ssh", "soce", "toce"]
    var_files = {v: [f for f in npy_files if v in f.name.lower()] for v in variables}

    for v, files in var_files.items():
        print(f"\n--- Variable: {v.upper()} ---")
        print(f"Total files found for {v}: {len(files)}")
        
        if files:
            # Sample first, middle, and last snapshots
            sample_indices = [0, len(files) // 2, len(files) - 1]
            sample_files = [files[i] for i in sample_indices]
            
            for i, sf in enumerate(sample_files):
                try:
                    arr = np.load(sf)
                    print(f"  File: {sf.name}")
                    print(f"    Shape: {arr.shape}")
                    print(f"    Dtype: {arr.dtype}")
                    
                    # Compute statistics on valid (non-NaN) values
                    nan_count = np.isnan(arr).sum()
                    nan_pct = (nan_count / arr.size) * 100
                    valid_vals = arr[~np.isnan(arr)]
                    
                    if valid_vals.size > 0:
                        print(f"    Range: [{valid_vals.min():.4f}, {valid_vals.max():.4f}]")
                        print(f"    Mean:  {valid_vals.mean():.4f} | Std: {valid_vals.std():.4f}")
                    else:
                        print("    Warning: All values in this file are NaN.")
                        
                    print(f"    NaN / Land Mask Count: {nan_count} ({nan_pct:.2f}%)")
                    
                    # Trigger detailed tabular head inspection on the first file of each variable
                    if i == 0:
                        inspect_array_head_and_depths(sf, v)
                        
                except Exception as e:
                    print(f"  Error reading {sf.name}: {e}")
        else:
            print(f"  No files matched variable keyword '{v}'. Check filename conventions.")
    
    print("\n" + "=" * 60)
    print("Inspection complete. Check whether shapes match token extraction expectations.")
    print("=" * 60)

if __name__ == "__main__":
    target_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    inspect_dino_dataset(target_dir)