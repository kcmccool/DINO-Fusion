import os
import sys
import pickle
import numpy as np
import torch
from pathlib import Path

# Target data directory
DATA_DIR = Path(r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\Diffusion_Model\data")
PKL_FILES = ["soce_info.pkl", "ssh_info.pkl", "toce_info.pkl"]

def inspect_depth_array(arr, source_name=""):
    """Helper to check if an array represents depth levels and print them in meters."""
    arr_np = arr.cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    
    # Check if this looks like a vertical depth coordinate array (e.g., length matching our 36 depth levels)
    if arr_np.ndim == 1 and arr_np.size > 1:
        print(f"\n    🌊 [DEPTH ANALYSIS FOUND IN {source_name}]")
        print(f"    {'Index':<8} | {'Depth (Meters)':<15}")
        print(f"    {'-'*8}-+-{'-'*15}")
        for idx, val in enumerate(arr_np):
            print(f"    {idx:<8} | {val:>15.4f}")
        print(f"    {'-'*25}\n")

def inspect_structure(obj, name="root", indent=0):
    """Recursively inspect object types, shapes, dimensions, and statistics."""
    spacing = " " * indent
    
    if isinstance(obj, dict):
        print(f"{spacing} [{name}] Dictionary with {len(obj)} keys: {list(obj.keys())}")
        
        # Check if any dictionary key explicitly points to depth data
        for key, val in obj.items():
            full_key_name = f"{name}['{key}']"
            if any(k in key.lower() for k in ["depth", "gdept", "z_coord"]):
                if isinstance(val, (np.ndarray, torch.Tensor, list, tuple)):
                    inspect_depth_array(val, source_name=full_key_name)
            
            inspect_structure(val, name=full_key_name, indent=indent + 4)
            
    elif isinstance(obj, (np.ndarray, torch.Tensor)):
        is_torch = isinstance(obj, torch.Tensor)
        shape = tuple(obj.shape)
        dtype = obj.dtype
        size_mb = (obj.element_size() * obj.nelement() / (1024 ** 2)) if is_torch else (obj.nbytes / (1024 ** 2))
        
        # Calculate summary statistics
        has_nan = bool(torch.isnan(obj).any().item()) if is_torch else bool(np.isnan(obj).any())
        
        try:
            min_val = float(obj.min().item()) if is_torch else float(np.nanmin(obj))
            max_val = float(obj.max().item()) if is_torch else float(np.nanmax(obj))
            mean_val = float(obj.mean().item()) if is_torch else float(np.nanmean(obj))
            stats_str = f"Min={min_val:.4f}, Max={max_val:.4f}, Mean={mean_val:.4f}"
        except Exception:
            stats_str = "Stats calculation skipped"
            
        print(f"{spacing} [{name}] {'Tensor' if is_torch else 'Array'}")
        print(f"{spacing}    • Shape : {shape}")
        print(f"{spacing}    • Type  : {dtype}")
        print(f"{spacing}    • Size  : {size_mb:.2f} MB")
        print(f"{spacing}    • NaNs  : {has_nan}")
        print(f"{spacing}    • Stats : {stats_str}")

        # Automatically trigger depth printout if shape matches vertical depth dimension (e.g., 36 levels)
        if len(shape) == 1 and shape[0] in [36, 35, 75]:  # Common NEMO vertical resolution sizes
            inspect_depth_array(obj, source_name=name)

    elif isinstance(obj, (list, tuple)):
        container_type = "List" if isinstance(obj, list) else "Tuple"
        print(f"{spacing} [{name}] {container_type} with {len(obj)} items")
        if len(obj) > 0:
            # Check if list itself looks like a list of depth values (e.g. length 36 of numbers)
            if len(obj) in [36, 35, 75] and all(isinstance(x, (int, float, np.number)) for x in obj):
                inspect_depth_array(obj, source_name=name)
            else:
                inspect_structure(obj[0], name=f"{name}[0]", indent=indent + 4)

    else:
        # Scalar / string / metadata object
        val_preview = str(obj)
        if len(val_preview) > 80:
            val_preview = val_preview[:77] + "..."
        print(f"{spacing}🔹 [{name}] Type: {type(obj).__name__} | Value: {val_preview}")


def main():
    print("=" * 70)
    print(" DATASET PICKLE FILE & DEPTH METERS INSPECTION")
    print("=" * 70)
    
    if not DATA_DIR.exists():
        print(f" Error: Data directory not found at {DATA_DIR}")
        return 1

    for filename in PKL_FILES:
        filepath = DATA_DIR / filename
        print(f"\n Inspecting File: {filename}")
        print("-" * 50)
        
        if not filepath.exists():
            print(f" File not found at path: {filepath}")
            continue

        try:
            with open(filepath, "rb") as f:
                data = pickle.load(f)
            inspect_structure(data, name=filename)
        except Exception as e:
            print(f" Failed to load {filename}: {e}")

    print("\n" + "=" * 70)
    print(" INSPECTION COMPLETE")
    print("=" * 70)
    return 0

if __name__ == "__main__":
    sys.exit(main())