import sys
import xarray as xr
from pathlib import Path

# New simulation output files
NEW_FILES = [
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\DINO_1m_grid_T.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\DINO_1m_To_1y_grid_T.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\DINO_1y_grid_U.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\DINO_1y_grid_V.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\DINO_1y_grid_W.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\DINO_00576000_restart.nc",
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\50\mesh_mask.nc",
]

def inspect_file(path_str: str):
    path = Path(path_str)
    print(f"\n==================================================")
    print(f"📂 [File] {path.name}")
    print(f"   Path: {path}")

    if not path.exists():
        print("   ❌ File not found!")
        return

    try:
        # decode_times=False handles custom NEMO simulation calendars gracefully
        ds = xr.open_dataset(path, decode_times=False)
        
        dims_dict = dict(ds.sizes)
        print(f"   • Dimensions: {dims_dict}")
        
        vars_list = list(ds.data_vars.keys())
        print(f"   • Total Data Variables: {len(vars_list)}")
        print(f"   • Variables: {vars_list}")

        # Check for key ocean variables needed by DINO-Fusion
        target_vars = ["toce", "soce", "ssh", "votemper", "vosaline", "sossheig", "uoce", "voce", "woce", "tn", "sn"]
        found = [v for v in target_vars if v in ds.data_vars]
        if found:
            print("   • Key State Variables Present:")
            for v in found:
                shape = ds[v].shape
                print(f"     - {v:10s} | Shape: {str(shape):20s} | Dtype: {ds[v].dtype}")

        # Check total time steps
        for time_dim in ["time_counter", "time", "t"]:
            if time_dim in ds.sizes:
                print(f"   • Total Time Steps ({time_dim}): {ds.sizes[time_dim]}")
                break

        ds.close()

    except Exception as e:
        print(f"   ❌ Error opening dataset: {e}")

if __name__ == "__main__":
    print("🔍 INSPECTING NEW NEMO SIMULATION OUTPUTS...")
    for fp in NEW_FILES:
        inspect_file(fp)
    print("\n==================================================")
    print(" INSPECTION COMPLETE")
    print("==================================================")