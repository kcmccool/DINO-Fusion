# SPDX-License-Identifier: Apache-2.0
import os
import csv
import torch
import numpy as np
from pathlib import Path
import yaml
import sys
from scipy.interpolate import interp1d

sys.path.append(str(Path(__file__).resolve().parent.parent))

from DINO_Fusion_GridInvariant.dataset import GridInvariantTokenDataset
from DINO_Fusion_GridInvariant.perceiver_diffusion import PerceiverDiffusion
from DINO_Fusion_GridInvariant.ctx import GridContext
from DINO_Fusion_GridInvariant.base_config import GridInvariantTrainingConfig

def interpolate_to_full_depth_vectorized(
    sliced_grid: np.ndarray, 
    full_depths: np.ndarray, 
    sliced_depths: np.ndarray
) -> np.ndarray:
    """
    Optimized vectorized interpolation of a 3D ocean variable from sliced depth 
    levels back to full NEMO depths (18 -> 36 levels) across all (lat, lon) columns.
    """
    if sliced_grid.ndim != 3:
        return sliced_grid  # 2D fields like SSH pass through unchanged

    D_full = len(full_depths)
    D_sliced, H, W = sliced_grid.shape
    
    full_grid = np.full((D_full, H, W), np.nan, dtype=np.float32)

    # Reshape to (D_sliced, H * W) for vectorized column processing
    flat_sliced = sliced_grid.reshape(D_sliced, -1)
    flat_full = np.full((D_full, H * W), np.nan, dtype=np.float32)

    # Find valid columns (non-all-NaN)
    valid_cols = ~np.isnan(flat_sliced).all(axis=0)
    
    if valid_cols.any():
        sub_sliced = flat_sliced[:, valid_cols]
        
        # Build 1D interpolator across depth axis (axis=0)
        f_interp = interp1d(
            sliced_depths, 
            sub_sliced, 
            kind='linear', 
            axis=0, 
            fill_value="extrapolate",
            bounds_error=False
        )
        interpolated = f_interp(full_depths)
        
        # Handle land/invalid points where original data was NaN
        original_nan_mask = np.isnan(sub_sliced[0]) # reference mask per column
        interpolated[:, original_nan_mask] = np.nan

        flat_full[:, valid_cols] = interpolated

    return flat_full.reshape(D_full, H, W)


def evaluate_all_snapshots(config: GridInvariantTrainingConfig, ckpt_path: str = None, save_reconstructed: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Evaluation] Initializing full dataset evaluation on device: {device}")

    # 1. Initialize GridContext
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    full_depths = grid_ctx.depths.cpu().numpy()

    # 2. Convert boundaries into slice objects
    fields_slices = {}
    sliced_depths_map = {}
    if hasattr(config, "fields") and config.fields:
        for var_name, bounds in config.fields.items():
            if isinstance(bounds, list):
                slc = slice(*bounds)
            elif isinstance(bounds, slice):
                slc = bounds
            else:
                slc = slice(None)
            fields_slices[var_name] = slc
            sliced_depths_map[var_name] = full_depths[slc]

    # 3. Load full dataset (1800 snapshots)
    print(f"Loading dataset with num_samples = 1800...")
    dataset = GridInvariantTokenDataset(
        data_dir=os.path.dirname(config.data_file),
        grid_ctx=grid_ctx,
        var_id_map=config.var_id_map,
        num_samples=1800,
        subsample_tokens=None,
        fields=fields_slices if fields_slices else None
    )

    # 4. Initialize model architecture
    model = PerceiverDiffusion(
        num_variable_types=len(config.var_id_map),
        embedding_dim=config.arch.embedding_dim,
        num_latents=config.arch.num_latents,
        latent_dim=config.arch.latent_dim,
        num_heads=config.arch.num_heads,
        depth=config.arch.depth
    ).to(device)

    if ckpt_path is None:
        ckpt_files = sorted(Path(config.output_dir).glob("dino_fusion_epoch_*.pt"))
        if not ckpt_files:
            raise FileNotFoundError(f"No checkpoint files found in {config.output_dir}")
        ckpt_path = str(ckpt_files[-1])

    print(f"Loading checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    recon_output_dir = Path(config.output_dir) / "reconstructed_grids_nemo_ready"
    if save_reconstructed:
        recon_output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(config.output_dir) / "evaluation_metrics.csv"
    csv_file = open(csv_path, mode="w", newline="")
    csv_writer = csv.writer(csv_file)
    
    var_names = sorted(config.var_id_map.keys())
    header = ["snapshot_idx"] + [f"{v}_rmse" for v in var_names]
    csv_writer.writerow(header)

    print(f"Starting fast vectorized evaluation across all {len(dataset)} snapshots...")
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            sample_vals, coords_4d, var_ids = dataset[idx]
            
            sample_vals_batched = sample_vals.unsqueeze(0).to(device)
            coords_4d_batched = coords_4d.unsqueeze(0).to(device)
            var_ids_batched = var_ids.unsqueeze(0).to(device)

            timesteps = torch.tensor([0], device=device).long()
            pred_tokens = model(
                noisy_values=sample_vals_batched,
                coords_4d=coords_4d_batched,
                var_ids=var_ids_batched,
                timesteps=timesteps
            )

            pred_grids_sliced = dataset.reconstruct_tokens_to_grids(
                tokens=pred_tokens,
                var_ids=var_ids_batched,
                batch_idx=0,
                denormalize=True
            )

            true_grids_sliced = dataset.reconstruct_tokens_to_grids(
                tokens=sample_vals,
                var_ids=var_ids,
                batch_idx=0,
                denormalize=True
            )

            snapshot_row = [idx]
            rmse_summary_str = []

            for var_name in var_names:
                pred_sliced = pred_grids_sliced[var_name]
                true_sliced = true_grids_sliced[var_name]

                valid_mask = ~np.isnan(true_sliced) & ~np.isnan(pred_sliced)
                if valid_mask.sum() > 0:
                    mse = np.mean((pred_sliced[valid_mask] - true_sliced[valid_mask]) ** 2)
                    rmse = np.sqrt(mse)
                else:
                    rmse = np.nan

                snapshot_row.append(rmse)
                rmse_summary_str.append(f"{var_name}: {rmse:.4f}")

                # Upsample to full NEMO depth levels
                if pred_sliced.ndim == 3:
                    active_depths = sliced_depths_map.get(var_name, full_depths)
                    pred_nemo = interpolate_to_full_depth_vectorized(pred_sliced, full_depths, active_depths)
                else:
                    pred_nemo = pred_sliced

                if save_reconstructed:
                    np.save(recon_output_dir / f"{idx:05d}.{var_name}.nemo_ready.npy", pred_nemo)

            csv_writer.writerow(snapshot_row)

            if idx % 100 == 0 or idx == len(dataset) - 1:
                print(f" -> Snapshot {idx:04d}/{len(dataset)-1} | " + " | ".join(rmse_summary_str))

    csv_file.close()
    print(f"\n[Evaluation] Finished processing all snapshots!")
    print(f"[Evaluation] NEMO-ready grids saved to: {recon_output_dir}")
    print(f"[Evaluation] Metrics exported to: {csv_path}")


if __name__ == "__main__":
    config = GridInvariantTrainingConfig()
    config_path = Path("config.yaml")
    if not config_path.exists():
        candidate = Path(__file__).parent / "config.yaml"
        if candidate.exists():
            config_path = candidate

    if config_path.exists():
        with open(config_path, "r") as f:
            yaml_cfg = yaml.safe_load(f)
            if yaml_cfg:
                for key, val in yaml_cfg.items():
                    if hasattr(config, key):
                        target_attr = getattr(config, key)
                        if isinstance(val, dict) and hasattr(target_attr, "__dict__"):
                            for sub_key, sub_val in val.items():
                                if hasattr(target_attr, sub_key):
                                    setattr(target_attr, sub_key, sub_val)
                        else:
                            setattr(config, key, val)

    evaluate_all_snapshots(config, save_reconstructed=True)