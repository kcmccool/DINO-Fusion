import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, Optional
from pathlib import Path

from ctx import GridContext
from augment_input import make_4d_coordinate_grid
from features import construct_ocean_feature_tensor


class GridInvariantTokenDataset(Dataset):
    """Dataset for grid-invariant ocean tokens with multi-channel DINO feature tensor support (32 channels)

    and per-depth standardization.
    """

    def __init__(
        self,
        data_dir: str,
        grid_ctx: GridContext,
        var_id_map: Dict[str, int],
        num_samples: int = 1800,
        subsample_tokens: Optional[int] = None,
        fields: Optional[Dict[str, slice]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.infos_dir = self.data_dir / "infos"
        self.grid_ctx = grid_ctx
        self.var_id_map = var_id_map
        self.num_samples = num_samples
        self.subsample_tokens = subsample_tokens
        self.var_names = sorted(
            var_id_map.keys(), key=lambda name: var_id_map[name]
        )

        def _to_slice(val):
            if val is None or val == "None":
                return slice(None)
            if isinstance(val, (list, tuple)):
                return slice(*val)
            return val

        self.fields = {k: _to_slice(v) for k, v in (fields or {}).items()}

        # 1. Load pre-computed normalization stats and masks
        self.means = {}
        self.stds = {}
        self.masks = {}

        for name in self.var_names:
            mean_arr = np.load(self.infos_dir / f"mean.{name}.npy")
            std_arr = np.load(self.infos_dir / f"std.{name}.npy")
            mask_arr = np.load(self.infos_dir / f"mask.{name}.npy")

            if name in self.fields:
                slc = self.fields[name]
                mean_arr = mean_arr[slc]
                std_arr = std_arr[slc]
                mask_arr = mask_arr[slc]

            self.means[name] = mean_arr
            self.stds[name] = std_arr
            self.masks[name] = mask_arr

        # Convert mean/std to torch tensors for broadcasting [D, 1, 1]
        device = self.grid_ctx.lat.device
        toce_mean_t = (
            torch.from_numpy(self.means["toce"]).float().to(device)
            if "toce" in self.means
            else None
        )
        toce_std_t = (
            torch.from_numpy(self.stds["toce"]).float().to(device)
            if "toce" in self.stds
            else None
        )

        soce_mean_t = (
            torch.from_numpy(self.means["soce"]).float().to(device)
            if "soce" in self.means
            else None
        )
        soce_std_t = (
            torch.from_numpy(self.stds["soce"]).float().to(device)
            if "soce" in self.stds
            else None
        )

        # 2. Tokenize dataset with multi-channel feature tensors (32 dimensions)
        self.samples_values = []
        all_coords = []
        all_var_ids = []

        lat = self.grid_ctx.lat
        lon = self.grid_ctx.lon
        depths = self.grid_ctx.depths
        max_depth = depths.max() if depths.max() > 0 else torch.tensor(1.0)

        for idx in range(num_samples):
            prefix = f"{idx:05d}"

            # Load raw 3D arrays for toce and soce
            toce_path = self.data_dir / f"{prefix}.toce.npy"
            soce_path = self.data_dir / f"{prefix}.soce.npy"

            if not toce_path.exists() or not soce_path.exists():
                raise FileNotFoundError(
                    f"Required toce or soce npy files missing for sample {prefix}"
                )

            toce_np = np.load(toce_path)
            soce_np = np.load(soce_path)

            if "toce" in self.fields:
                toce_np = toce_np[self.fields["toce"]]
            if "soce" in self.fields:
                soce_np = soce_np[self.fields["soce"]]

            toce_mask = self.masks.get("toce", np.isnan(toce_np))
            if toce_mask.ndim == 3 and toce_np.shape == toce_mask.shape:
                valid_spatial_mask = ~toce_mask
            else:
                valid_spatial_mask = ~np.isnan(toce_np)

            # Mask invalid ocean grid points
            toce_np_clean = np.where(valid_spatial_mask, toce_np, 0.0)
            soce_np_clean = np.where(valid_spatial_mask, soce_np, 0.0)

            toce_tensor = torch.from_numpy(toce_np_clean).float().to(device)
            soce_tensor = torch.from_numpy(soce_np_clean).float().to(device)

            # Step A: Construct 32-channel feature tensor in RAW physical units
            # Shape: [32, D, H, W]
            feature_tensor_32 = construct_ocean_feature_tensor(
                toce_tensor, soce_tensor, self.grid_ctx
            )

            # Step B: Apply Depth-Level Standardization post-feature construction
            valid_mask_t = torch.from_numpy(valid_spatial_mask).to(device)

            # Standardize Temperature (Channel 0) & T-Stencil (Channels 3..8)
            if toce_mean_t is not None and toce_std_t is not None:
                feature_tensor_32[0] = (
                    feature_tensor_32[0] - toce_mean_t
                ) / (toce_std_t + 1e-8)
                feature_tensor_32[3:9] = (
                    feature_tensor_32[3:9] - toce_mean_t.unsqueeze(0)
                ) / (toce_std_t.unsqueeze(0) + 1e-8)

            # Standardize Salinity (Channel 1) & S-Stencil (Channels 9..14)
            if soce_mean_t is not None and soce_std_t is not None:
                feature_tensor_32[1] = (
                    feature_tensor_32[1] - soce_mean_t
                ) / (soce_std_t + 1e-8)
                feature_tensor_32[9:15] = (
                    feature_tensor_32[9:15] - soce_mean_t.unsqueeze(0)
                ) / (soce_std_t.unsqueeze(0) + 1e-8)

            # Standardize N^2 (Channel 2) & N^2-Stencil (Channels 15..20) per depth level
            n2_chan = feature_tensor_32[2]  # Shape: [D, H, W]
            D_dim = n2_chan.shape[0]

            n2_means = torch.zeros((D_dim, 1, 1), device=device)
            n2_stds = torch.ones((D_dim, 1, 1), device=device)

            for d_idx in range(D_dim):
                layer_valid = valid_mask_t[d_idx]
                if layer_valid.any():
                    vals = n2_chan[d_idx][layer_valid]
                    n2_means[d_idx] = vals.mean()
                    n2_stds[d_idx] = vals.std().clamp(min=1e-8)

            feature_tensor_32[2] = (feature_tensor_32[2] - n2_means) / n2_stds
            feature_tensor_32[15:21] = (
                feature_tensor_32[15:21] - n2_means.unsqueeze(0)
            ) / n2_stds.unsqueeze(0)

            # Step C: Permute and extract valid ocean tokens
            # Shape: [D, H, W, 32] -> [N_total, 32]
            feat_permuted = feature_tensor_32.permute(1, 2, 3, 0)
            flat_features = feat_permuted.reshape(-1, feat_permuted.shape[-1])
            flat_mask = torch.from_numpy(valid_spatial_mask).reshape(-1)

            valid_sample_tokens = (
                flat_features[flat_mask].cpu().numpy().astype(np.float32)
            )
            self.samples_values.append(valid_sample_tokens)

            # Build synchronized coordinates
            if idx == 0:
                sliced_depths = (
                    depths[self.fields.get("toce", slice(None))]
                    if depths is not None
                    else depths
                )
                normalized_depths = sliced_depths / (max_depth + 1e-8)
                coords_4d = make_4d_coordinate_grid(
                    lat, lon, normalized_depths, normalize_depth=False
                )  # [D, H, W, 4]

                flat_coords = coords_4d.reshape(-1, 4)
                valid_coords = flat_coords[flat_mask]

                all_coords.append(valid_coords)
                base_var_id = self.var_id_map.get("toce", 0)
                all_var_ids.append(
                    torch.full(
                        (valid_coords.shape[0],),
                        base_var_id,
                        dtype=torch.int64,
                    )
                )

        self.samples_values = np.stack(
            self.samples_values, axis=0
        )  # [num_samples, N_valid, 32]
        self.full_coords_4d = torch.cat(all_coords, dim=0)
        self.full_var_ids = torch.cat(all_var_ids, dim=0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        sample_vals = torch.from_numpy(self.samples_values[idx])
        coords = self.full_coords_4d.clone()
        var_ids = self.full_var_ids.clone()

        if (
            self.subsample_tokens is not None
            and self.subsample_tokens < sample_vals.shape[0]
        ):
            indices = torch.randperm(sample_vals.shape[0])[
                : self.subsample_tokens
            ]
            sample_vals = sample_vals[indices]
            var_ids = var_ids[indices]
            coords = coords[indices]

        return sample_vals, coords, var_ids

    def reconstruct_tokens_to_grids(
        self,
        tokens: torch.Tensor,
        var_ids: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        denormalize: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Unpacks flattened predictions back to 3D grid shape and applies denormalization."""
        if tokens.dim() == 3:
            vals = tokens[batch_idx].detach().cpu().numpy()
        else:
            vals = tokens.detach().cpu().numpy()

        # Extract primary variable channel (Channel 0 for toce)
        if vals.ndim == 2 and vals.shape[1] > 1:
            vals = vals[:, 0]

        reconstructed = {}
        id_to_name = {v_id: name for name, v_id in self.var_id_map.items()}

        for v_id, name in id_to_name.items():
            mask = self.masks[name]
            full_shape = mask.shape

            grid_out = np.full(full_shape, np.nan, dtype=np.float32)
            valid_flat = (~mask).reshape(-1)

            min_len = min(len(vals), valid_flat.sum())
            flat_indices = np.where(valid_flat)[0][:min_len]
            grid_out.reshape(-1)[flat_indices] = vals[:min_len]

            if denormalize and name in self.means and name in self.stds:
                grid_out = grid_out * self.stds[name] + self.means[name]
                grid_out[mask] = np.nan

            reconstructed[name] = grid_out

        return reconstructed