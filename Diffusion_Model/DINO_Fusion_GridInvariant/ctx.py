
import dataclasses
from typing import Optional, Tuple

import torch
import xarray as xr

from augment_input import make_4d_coordinate_grid


@dataclasses.dataclass(frozen=True)
class GridContext:
    """Grid metadata for generic grid-invariant tokenization."""

    lat: torch.Tensor
    lon: torch.Tensor
    depths: Optional[torch.Tensor] = None
    label_mask: Optional[torch.Tensor] = None
    area_weights: Optional[torch.Tensor] = None

    def __post_init__(self):
        object.__setattr__(self, "lat", self._ensure_tensor(self.lat))
        object.__setattr__(self, "lon", self._ensure_tensor(self.lon))
        if self.depths is None:
            object.__setattr__(self, "depths", torch.tensor([0.0], dtype=torch.float32))
        else:
            object.__setattr__(self, "depths", self._ensure_tensor(self.depths).float())

        if self.label_mask is not None:
            object.__setattr__(self, "label_mask", self._ensure_tensor(self.label_mask).bool())

        if self.area_weights is not None:
            object.__setattr__(self, "area_weights", self._ensure_tensor(self.area_weights).float())

    @classmethod
    def from_mesh_mask(cls, mesh_mask_path: str) -> "GridContext":
        """Initialize GridContext with coordinates and depths from the DINO mesh mask NetCDF file."""

        with xr.open_dataset(mesh_mask_path) as ds:
            # Extract 2D spatial coordinates (dropping the time_counter dimension)
            lat = torch.tensor(ds['gphit'].isel(time_counter=0).values, dtype=torch.float32)
            lon = torch.tensor(ds['glamt'].isel(time_counter=0).values, dtype=torch.float32)

            # Extract 36 vertical depth levels
            depths = torch.tensor(ds['nav_lev'].values, dtype=torch.float32)

        # Masking is handled natively by dataset.py via infos/mask.{name}.npy files,
        # so label_mask is left optional here to prevent redundancy.
        return cls(lat=lat, lon=lon, depths=depths, label_mask=None)

    @staticmethod
    def _ensure_tensor(value):
        if isinstance(value, torch.Tensor):
            return value
        return torch.as_tensor(value)

    def to(self, device: torch.device) -> "GridContext":
        return dataclasses.replace(
            self,
            lat=self.lat.to(device),
            lon=self.lon.to(device),
            depths=self.depths.to(device) if self.depths is not None else None,
            label_mask=self.label_mask.to(device) if self.label_mask is not None else None,
            area_weights=self.area_weights.to(device) if self.area_weights is not None else None,
        )

    @property
    def shape(self) -> Tuple[int, int, int]:
        """Return (D, H, W) for the underlying token grid."""
        H, W = self.spatial_shape
        return len(self.depths), H, W

    @property
    def spatial_shape(self) -> Tuple[int, int]:
        lat = self.lat
        lon = self.lon
        if lat.ndim == 1 and lon.ndim == 1:
            return len(lat), len(lon)
        if lat.ndim == 2 and lon.ndim == 2:
            return lat.shape
        raise ValueError("lat/lon must be either 1D or 2D tensors")

    def token_coords(self, depths: Optional[torch.Tensor] = None) -> torch.Tensor:
        depths = self.depths if depths is None else self._ensure_tensor(depths).float()
        coords = make_4d_coordinate_grid(self.lat, self.lon, depths)
        return coords.reshape(-1, 4)

    def token_mask(self, depths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.label_mask is None:
            return torch.ones(self.token_coords(depths=depths).shape[0], dtype=torch.bool)

        depth_values = self.depths if depths is None else self._ensure_tensor(depths).float()
        mask = self.label_mask
        if mask.ndim == 2:
            expanded = mask.unsqueeze(0).expand(len(depth_values), -1, -1)
            return expanded.reshape(-1).bool()

        if mask.ndim == 3:
            if mask.shape[0] != len(depth_values):
                raise ValueError(
                    "3D label_mask depth dimension must match depths length"
                )
            return mask.reshape(-1).bool()

        raise ValueError("label_mask must be 2D or 3D")

    def token_area_weights(self, depths: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        if self.area_weights is None:
            return None

        depth_values = self.depths if depths is None else self._ensure_tensor(depths).float()
        weights = self.area_weights
        if weights.ndim == 2:
            expanded = weights.unsqueeze(0).expand(len(depth_values), -1, -1)
            return expanded.reshape(-1, 1).float()

        if weights.ndim == 3:
            if weights.shape[0] != len(depth_values):
                raise ValueError(
                    "3D area_weights depth dimension must match depths length"
                )
            return weights.reshape(-1, 1).float()

        raise ValueError("area_weights must be 2D or 3D")
