import os
import numpy as np
from pathlib import Path

# Path to your generated evaluation directory
TARGET_DIR = Path(r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C1_clean")

def detailed_dataset_analysis(directory: Path):
    print("=" * 80)
    print(f" DIRECTORY AUDIT & DATASET ANALYSIS: {directory.name}")
    print(f"   Full Path: {directory}")
    print("=" * 80)
    
    if not directory.exists():
        print(f" Error: Directory '{directory}' does not exist!")
        return

    # -------------------------------------------------------------------------
    # STEP 1: DIRECTORY FILE AUDIT
    # -------------------------------------------------------------------------
    all_items = sorted(list(directory.iterdir()))
    npy_files = [f for f in all_items if f.suffix == ".npy"]
    other_files = [f for f in all_items if f.suffix != ".npy"]

    print("\n1. FILE AUDIT (Verifying Total Number of Variables)")
    print(f"   • Total items in directory: {len(all_items)}")
    print(f"   • NumPy (.npy) Files Found ({len(npy_files)} total):")
    for f in npy_files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"     - {f.name:15s} | Disk Size: {size_mb:6.2f} MB")
    
    if other_files:
        print(f"   • Other Files Found ({len(other_files)} total):")
        for f in other_files:
            print(f"     - {f.name}")
    else:
        print("   • No other files present in this folder.")
        
    print(f"\n   CONCLUSION: There are exactly {len(npy_files)} physical variables in this folder.")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 2: VARIABLE-BY-VARIABLE DEEP INSPECTION
    # -------------------------------------------------------------------------
    for npy_path in npy_files:
        var_name = npy_path.stem
        data = np.load(npy_path)
        
        print(f"\n DETAILED BREAKDOWN: Variable '{var_name}' ({npy_path.name})")
        print("-" * 80)
        
        # Dimensions and Memory
        n_snaps, n_levels, ny, nx = data.shape
        print(f"   [1. Tensor Dimensions & Memory]")
        print(f"   • Full Shape             : {data.shape}")
        print(f"   • Dimension Order        : (Snapshots={n_snaps}, Depth Levels={n_levels}, Y={ny}, X={nx})")
        print(f"   • Data Type (dtype)      : {data.dtype}")
        print(f"   • RAM Memory Size        : {data.nbytes / (1024 * 1024):.2f} MB")

        # Masking / NaNs Analysis
        nan_mask = np.isnan(data)
        total_cells = data.size
        nan_cells = int(np.sum(nan_mask))
        valid_cells = total_cells - nan_cells
        
        print(f"\n   [2. Land vs. Ocean Masking]")
        print(f"   • Total Grid Elements    : {total_cells:,}")
        print(f"   • Valid Ocean Cells      : {valid_cells:,} ({valid_cells / total_cells * 100:.2f}%)")
        print(f"   • Masked Land (NaNs)     : {nan_cells:,} ({nan_cells / total_cells * 100:.2f}%)")

        # Overall Physical Statistics
        valid_data = data[~nan_mask]
        print(f"\n   [3. Global Physical Statistics (Across All Ocean Cells & Snapshots)]")
        print(f"   • Minimum Value          : {valid_data.min():.4f}")
        print(f"   • Maximum Value          : {valid_data.max():.4f}")
        print(f"   • Mean Value             : {valid_data.mean():.4f}")
        print(f"   • Standard Deviation     : {valid_data.std():.4f}")

        # First 15 Raw Numerical Values
        snap0 = data[0]
        snap0_valid = snap0[~np.isnan(snap0)]
        print(f"\n   [4. First 15 Raw Ocean Entries (Snapshot 0, Flattened)]")
        print(f"     {np.round(snap0_valid[:15], 4)}")

        # Snapshot Variation Check (Are the 8 samples different?)
        print(f"\n   [5. Snapshot Diversity Check (Ocean Mean & Std per Snapshot)]")
        print(f"   {'Snapshot':<10} | {'Ocean Mean':<12} | {'Ocean Std':<12} | {'Min':<10} | {'Max':<10}")
        print("   " + "-" * 60)
        for s in range(n_snaps):
            s_data = data[s]
            s_valid = s_data[~np.isnan(s_data)]
            print(f"   Snapshot {s:<2} | {s_valid.mean():<12.4f} | {s_valid.std():<12.4f} | {s_valid.min():<10.4f} | {s_valid.max():<10.4f}")

        # Depth Profile Sampling for 3D variables (36 levels)
        if n_levels > 1:
            print(f"\n   [6. Depth Profile Breakdown across Vertical Levels (Snapshot 0)]")
            print(f"   {'Level (z)':<10} | {'Ocean Cells':<12} | {'Mean':<10} | {'Std':<10} | {'Min':<10} | {'Max':<10}")
            print("   " + "-" * 70)
            
            # Sample surface, shallow, mid-water, deep water, and bottom levels
            sample_levels = [0, 5, 10, 15, 20, 25, 30, n_levels - 1]
            for z in sample_levels:
                level_data = snap0[z]
                l_valid = level_data[~np.isnan(level_data)]
                if len(l_valid) > 0:
                    print(f"   Level {z:<4}   | {len(l_valid):<12} | {l_valid.mean():<10.4f} | {l_valid.std():<10.4f} | {l_valid.min():<10.4f} | {l_valid.max():<10.4f}")
                else:
                    print(f"   Level {z:<4}   | 0 (All Land) | N/A        | N/A        | N/A        | N/A")

        print("\n" + "=" * 80)

if __name__ == "__main__":
    detailed_dataset_analysis(TARGET_DIR)