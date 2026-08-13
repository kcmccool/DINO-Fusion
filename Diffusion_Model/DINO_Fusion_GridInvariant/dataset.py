# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, Optional
from pathlib import Path

from ctx import GridContext
from augment_input import make_4d_coordinate_grid


class GridInvariantTokenDataset(Dataset):
    """Dataset for grid-invariant ocean tokens with synchronized spatial coordinate handling."""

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
        self.var_names = sorted(var_id_map.keys(), key=lambda name: var_id_map[name])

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

        # 2. Tokenize dataset
        self.samples_values = []
        all_coords = []
        all_var_ids = []

        lat = self.grid_ctx.lat
        lon = self.grid_ctx.lon
        depths = self.grid_ctx.depths
        max_depth = depths.max() if depths.max() > 0 else torch.tensor(1.0)

        for idx in range(num_samples):
            prefix = f"{idx:05d}"
            sample_tokens = []

            for name in self.var_names:
                arr = np.load(self.data_dir / f"{prefix}.{name}.npy")

                if name in self.fields:
                    arr = arr[self.fields[name]]

                arr_norm = (arr - self.means[name]) / (self.stds[name] + 1e-8)
                mask = self.masks[name]
                valid_vals = arr_norm[~mask]

                sample_tokens.append(valid_vals.astype(np.float32))

                if idx == 0:
                    var_id = self.var_id_map[name]
                    slc = self.fields.get(name, slice(None))

                    if arr.ndim == 2:
                        surface_depth = depths[0:1] / (max_depth + 1e-8)
                        coords = make_4d_coordinate_grid(
                            lat, lon, surface_depth, normalize_depth=False
                        ).squeeze(0)  # Shape: [H, W, 4]

                    elif arr.ndim == 3:
                        sliced_depths = (
                            depths[slc] if slc is not None else depths
                        )
                        normalized_depths = sliced_depths / (max_depth + 1e-8)
                        coords = make_4d_coordinate_grid(
                            lat, lon, normalized_depths, normalize_depth=False
                        )  # Shape: [D, H, W, 4]

                    else:
                        raise ValueError(f"Unsupported array dimension {arr.ndim} for variable {name}")

                    mask_flat = mask.reshape(-1)
                    valid_coords = coords.reshape(-1, 4)[~mask_flat]

                    all_coords.append(valid_coords)
                    all_var_ids.append(
                        torch.full(
                            (valid_coords.shape[0],),
                            var_id,
                            dtype=torch.int64,
                        )
                    )

            combined_sample = np.concatenate(sample_tokens, axis=0)
            self.samples_values.append(combined_sample)

        self.samples_values = np.stack(self.samples_values, axis=0)
        self.full_coords_4d = torch.cat(all_coords, dim=0)
        self.full_var_ids = torch.cat(all_var_ids, dim=0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        sample_vals = torch.from_numpy(self.samples_values[idx]).unsqueeze(-1)
        coords = self.full_coords_4d.clone()
        var_ids = self.full_var_ids.clone()

        if (
            self.subsample_tokens is not None
            and self.subsample_tokens < sample_vals.shape[0]
        ):
            indices = torch.randperm(sample_vals.shape[0])[: self.subsample_tokens]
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
        """
        Unpacks flattened predictions back to grid shape. Requires full unsubsampled token sequence.
        """
        if tokens.dim() == 3:
            vals = tokens[batch_idx].detach().cpu().numpy().squeeze(-1)
        else:
            vals = tokens.detach().cpu().numpy().squeeze(-1)

        if var_ids is None:
            v_ids = self.full_var_ids.cpu().numpy()
        else:
            v_ids = (
                var_ids[batch_idx].detach().cpu().numpy()
                if var_ids.dim() == 2
                else var_ids.cpu().numpy()
            )

        reconstructed = {}
        id_to_name = {v_id: name for name, v_id in self.var_id_map.items()}

        for v_id, name in id_to_name.items():
            mask_filter = v_ids == v_id
            var_tokens = vals[mask_filter]

            mask = self.masks[name]
            full_shape = mask.shape

            grid_out = np.full(full_shape, np.nan, dtype=np.float32)
            valid_flat = (~mask).reshape(-1)

            min_len = min(len(var_tokens), valid_flat.sum())
            flat_indices = np.where(valid_flat)[0][:min_len]
            grid_out.reshape(-1)[flat_indices] = var_tokens[:min_len]

            if denormalize and name in self.means and name in self.stds:
                grid_out = grid_out * self.stds[name] + self.means[name]
                grid_out[mask] = np.nan

            reconstructed[name] = grid_out

        return reconstructed