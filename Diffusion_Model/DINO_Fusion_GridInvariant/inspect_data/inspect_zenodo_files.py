import os
import sys
import numpy as np
import xarray as xr
from pathlib import Path

# Zenodo files to inspect
FILES_TO_INSPECT = [
    # -------------------------------------------------------------------------
    # 1. MESH & DOMAIN GEOMETRY MASKS
    # -------------------------------------------------------------------------
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\Results\analysis-scripts\data\DINO_1deg_mesh_mask_david_renamed.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\Results\analysis-scripts\data\DINO_1deg_mesh_mask_david.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\Results\analysis-scripts\data\DINO_1deg_mesh_mask_renamed.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\Results\analysis-scripts\data\DINO_1deg_mesh_mask.nc",

    # -------------------------------------------------------------------------
    # 2. NETCDF OCEAN RESTART SNAPSHOTS
    # -------------------------------------------------------------------------
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\reference_restart_file\DINO_12960000_restart.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\restart_C2_David\DINO_11232000_restart.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\restart_no_C\DINO_11232000_restart.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\generated_C1_restart.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\generated_C2_restart.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\generated_restart_no_C_1_4deg.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\generated_restart_TS_1_4deg.nc",

    # -------------------------------------------------------------------------
    # 3. GENERATED NUMPY ARRAYS (EXPERIMENTAL RUNS)
    # -------------------------------------------------------------------------
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C1_clean\soce.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C1_clean\ssh.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C1_clean\toce.npy",
    
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C2_clean\soce.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C2_clean\ssh.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\chamon_C2_clean\toce.npy",

    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\constraint_TS_clean\soce.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\constraint_TS_clean\ssh.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\constraint_TS_clean\toce.npy",

    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\no_constraint_clean\soce.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\no_constraint_clean\ssh.npy",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\generated_npy_files\generated_npy_files\no_constraint_clean\toce.npy",
]

def inspect_netcdf(path: Path):
    """Inspects NetCDF (.nc) file dimensions, variables, and statistics."""
    print(f"\n [NetCDF Dataset] {path.name}")
    print(f"   • Path: {path}")
    try:
        ds = xr.open_dataset(path)
        print(f"   • Dimensions : {dict(ds.dims)}")
        print(f"   • Data Vars  : {list(ds.data_vars.keys())}")
        
        # Print info on key ocean variables if present
        target_vars = ["toce", "soce", "ssh", "toce_inst", "soce_inst", "ssh_inst", "mbathy", "tmask"]
        found_vars = [v for v in target_vars if v in ds.data_vars]
        if found_vars:
            print("   • Key Ocean Variables:")
            for v in found_vars:
                arr = ds[v].values
                has_nan = bool(np.isnan(arr).any())
                min_v = float(np.nanmin(arr)) if arr.size > 0 else float("nan")
                max_v = float(np.nanmax(arr)) if arr.size > 0 else float("nan")
                print(f"     - {v:12s} | Shape: {str(arr.shape):16s} | Min: {min_v:9.4f} | Max: {max_v:9.4f} | NaNs: {has_nan}")
        ds.close()
    except Exception as e:
        print(f"    Failed to open NetCDF file: {e}")

def inspect_npy(path: Path):
    """Inspects NumPy (.npy) file shape, type, and statistics."""
    print(f"\n [NumPy Array] {path.parent.name}/{path.name}")
    print(f"   • Path: {path}")
    try:
        arr = np.load(path, allow_pickle=True)
        size_mb = arr.nbytes / (1024 ** 2)
        has_nan = bool(np.isnan(arr).any()) if np.issubdtype(arr.dtype, np.number) else False
        
        if np.issubdtype(arr.dtype, np.number):
            min_v = float(np.nanmin(arr))
            max_v = float(np.nanmax(arr))
            mean_v = float(np.nanmean(arr))
            stats = f"Min={min_v:.4f}, Max={max_v:.4f}, Mean={mean_v:.4f}"
        else:
            stats = "Non-numeric array"

        print(f"   • Shape : {arr.shape}")
        print(f"   • Dtype : {arr.dtype}")
        print(f"   • Size  : {size_mb:.2f} MB")
        print(f"   • NaNs  : {has_nan}")
        print(f"   • Stats : {stats}")
    except Exception as e:
        print(f"    Failed to load NumPy file: {e}")

def main():
    print("=" * 80)
    print(" 🔍 ZENODO DATASET & RESTART FILE INSPECTION")
    print("=" * 80)

    for filepath_str in FILES_TO_INSPECT:
        path = Path(filepath_str)
        if not path.exists():
            print(f"\n⚠️ File Not Found: {path}")
            continue

        if path.suffix.lower() == ".nc":
            inspect_netcdf(path)
        elif path.suffix.lower() == ".npy":
            inspect_npy(path)
        else:
            print(f"\n Unknown file extension: {path.name}")

    print("\n" + "=" * 80)
    print(" INSPECTION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    sys.exit(main())