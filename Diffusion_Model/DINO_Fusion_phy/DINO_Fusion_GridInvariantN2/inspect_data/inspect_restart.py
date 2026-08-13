import xarray as xr
import numpy as np
import pandas as pd

# Path to the target NetCDF file
file_path = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\restart_files_1_4deg\restart_files_1_4deg\generated_restart_no_C_1_4deg.nc"

print("=" * 80)
print(f"ANALYZING NETCDF FILE: {file_path}")
print("=" * 80)

try:
    with xr.open_dataset(file_path) as ds:
        
        # 1. Dimensions
        print("\n--- 1. DATASET DIMENSIONS ---")
        for dim, size in ds.sizes.items():
            print(f"  • {dim}: {size}")

        # 2. Coordinates
        print("\n--- 2. COORDINATES ---")
        if ds.coords:
            for coord_name, coord in ds.coords.items():
                print(f"  • {coord_name}: shape={coord.shape}, dtype={coord.dtype}")
        else:
            print("  (No explicit coordinate variables defined)")

        # 3. Data Variables & Headers/Attributes
        print("\n--- 3. DATA VARIABLES & METADATA ---")
        for var_name, var in ds.data_vars.items():
            print(f"  • Variable: {var_name}")
            print(f"    - Shape       : {var.shape}")
            print(f"    - Dtype       : {var.dtype}")
            print(f"    - Dimensions  : {var.dims}")
            if var.attrs:
                # Print key attributes if present (e.g., units, standard_name)
                units = var.attrs.get('units', 'N/A')
                long_name = var.attrs.get('long_name', 'N/A')
                print(f"    - Long Name   : {long_name}")
                print(f"    - Units       : {units}")

        # 4. Sample Statistics & Entry Preview for Key Fields
        print("\n--- 4. SAMPLE VALUES & STATISTICS FOR KEY VARIABLES ---")
        # Target typical NEMO restart fields if they exist
        key_vars = ['tb', 'sb', 'sshn', 'tn', 'sn', 'ub', 'vb']
        
        for var_name in key_vars:
            if var_name in ds:
                v = ds[var_name]
                arr = v.values
                
                # Compute stats safely ignoring NaNs
                valid_vals = arr[~np.isnan(arr)]
                print(f"\n  [{var_name}]")
                print(f"    Shape : {v.shape}")
                if valid_vals.size > 0:
                    print(f"    Min   : {valid_vals.min():.4f}")
                    print(f"    Max   : {valid_vals.max():.4f}")
                    print(f"    Mean  : {valid_vals.mean():.4f}")
                    print(f"    Std   : {valid_vals.std():.4f}")
                else:
                    print("    Stats : Entirely NaN / Masked")
                
                # Preview first few non-zero or flattened elements
                flat_preview = arr.ravel()[:5]
                print(f"    Preview (first 5 elements): {flat_preview}")
            else:
                pass

        # 5. Full Xarray Representation Summary
        print("\n" + "=" * 80)
        print("FULL XARRAY DATASET SUMMARY:")
        print("=" * 80)
        print(ds)

except FileNotFoundError:
    print(f"\n[Error] File not found at: {file_path}")
    print("Please verify that the file path and directory structure are correct.")
except Exception as e:
    print(f"\n[Error] An unexpected error occurred while reading the NetCDF file: {e}")

# Path to your restart file
file_path = r"C:/2025/MSc CS AI/Thesis/NEMO Spin-Up Benchmark/DINO-Fusion/Results/analysis-scripts/data/DINO_1deg_mesh_mask.nc"

with xr.open_dataset(file_path) as ds:
    # Extract a small 5x5 subset from the top-left corner (y: 0 to 5, x: 0 to 5)
    lat_subset = ds['lat'].isel(y=slice(0, 5), x=slice(0, 5)).values
    lon_subset = ds['lon'].isel(y=slice(0, 5), x=slice(0, 5)).values

    print("=" * 60)
    print("LATITUDE SUBSET (Top-Left 5x5 Grid)")
    print("=" * 60)
    print(pd.DataFrame(lat_subset))

    print("\n" + "=" * 60)
    print("LONGITUDE SUBSET (Top-Left 5x5 Grid)")
    print("=" * 60)
    print(pd.DataFrame(lon_subset))

import xarray as xr
import pandas as pd

# Path to one of your matching mesh mask files
mask_path = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\Results\analysis-scripts\data\DINO_1deg_mesh_mask.nc"

with xr.open_dataset(mask_path) as ds:
    # Extract the 2D latitude and longitude grids for T-points (matching SSH, temperature, salinity)
    # Squeeze or select time if necessary (shape is usually (1, 199, 62))
    lat_coarse = ds['gphit'].squeeze().values
    lon_coarse = ds['glamt'].squeeze().values
    
    print("Successfully loaded coarse grid!")
    print("Latitude shape  :", lat_coarse.shape)  # Should be (199, 62)
    print("Longitude shape :", lon_coarse.shape) # Should be (199, 62)
    
    # Optional: Preview top-left corner
    print("\nLatitude Sub-grid (Top-Left 5x5):")
    print(pd.DataFrame(lat_coarse[:5, :5]))
    
    print("\nLongitude Sub-grid (Top-Left 5x5):")
    print(pd.DataFrame(lon_coarse[:5, :5]))

with xr.open_dataset(mask_path) as ds:
    print("Variables in your mesh mask file:")
    for var in ds.variables:
        print(f" - {var}: shape {ds[var].shape}, dims {ds[var].dims}")