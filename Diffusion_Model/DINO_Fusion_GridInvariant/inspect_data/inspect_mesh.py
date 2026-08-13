from pathlib import Path
import numpy as np
import xarray as xr


def inspect_mesh_mask(mesh_mask_path: str):
    path = Path(mesh_mask_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find mesh mask file at: {path}")

    print("=" * 80)
    print(f"INSPECTING NEMO MESH MASK: {path.name}")
    print("=" * 80)

    with xr.open_dataset(path) as ds:
        # Extract Vertical Depths
        if "nav_lev" in ds:
            depths = ds["nav_lev"].values
        elif "gdepw_1d" in ds:
            depths = ds["gdepw_1d"].values.squeeze()
        else:
            raise KeyError("Neither 'nav_lev' nor 'gdepw_1d' found in NetCDF.")

        num_levels = len(depths)
        max_depth = float(depths.max())

        # Extract cell thickness (e3t) if available
        if "e3t_1d" in ds:
            thicknesses = ds["e3t_1d"].values.squeeze()
        else:
            # Fallback estimation using deltas
            thicknesses = np.gradient(depths)

        print("\n--- COMPLETE VERTICAL DEPTH TABLE (nav_lev) ---")
        print(f"{'Level':<8} | {'Depth (meters)':<16} | {'Thickness (m)':<16} | {'Normalized Depth [0,1]':<22}")
        print("-" * 70)

        for idx, (d, t) in enumerate(zip(depths, thicknesses)):
            norm_d = d / max_depth
            print(f"{idx:<8d} | {d:<16.2f} | {t:<16.2f} | {norm_d:<22.6f}")

        print("-" * 70)
        print(f"Total Levels: {num_levels} | Max Depth: {max_depth:.2f} meters\n")

        # Recommended D0 parameters for loss function
        print("--- RECOMMENDED D0 PARAMETERS FOR DYNAMIC MASKED LOSS ---")
        for target_m in [250.0, 500.0, 1000.0]:
            d0_norm = target_m / max_depth
            print(f"  • Physical D0 = {target_m:4.0f} m  ==>  d0_norm = {d0_norm:.6f}")

    print("=" * 80)


if __name__ == "__main__":
    mesh_mask_file = r"C:/2025/MSc CS AI/Thesis/NEMO Spin-Up Benchmark/DINO-Fusion/Results/analysis-scripts/data/DINO_1deg_mesh_mask.nc"
    inspect_mesh_mask(mesh_mask_file)