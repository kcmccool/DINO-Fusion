import os
from pathlib import Path
import numpy as np

def inspect_infos_dir(infos_dir):
    infos_path = Path(infos_dir)
    if not infos_path.exists():
        print(f"Error: Infos directory not found at {infos_path}")
        return

    print(f"=" * 60)
    print(f"INSPECTING INFOS DIRECTORY: {infos_path.name}")
    print(f"=" * 60)
    
    npy_files = list(infos_path.glob("*.npy"))
    print(f"Total .npy info files found: {len(npy_files)}\n")

    for file_path in sorted(npy_files):
        try:
            arr = np.load(file_path)
            print(f"File: {file_path.name}")
            print(f"  Shape: {arr.shape}")
            print(f"  Dtype: {arr.dtype}")
            
            if "mask" in file_path.name:
                true_count = int(arr.sum())
                true_pct = (true_count / arr.size) * 100
                print(f"  Mask True (Land/Invalid) Count: {true_count} ({true_pct:.2f}%)")
            else:
                valid_vals = arr[~np.isnan(arr)]
                if valid_vals.size > 0:
                    print(f"  Range: [{valid_vals.min():.4f}, {valid_vals.max():.4f}]")
                    print(f"  Mean:  {valid_vals.mean():.4f} | Std: {valid_vals.std():.4f}")
                else:
                    print("  Values: All NaN.")
            print("-" * 40)
        except Exception as e:
            print(f"  Error reading {file_path.name}: {e}")

    print("=" * 60)
    print("Infos inspection complete.")
    print("=" * 60)

if __name__ == "__main__":
    target_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125\infos"
    inspect_infos_dir(target_dir)