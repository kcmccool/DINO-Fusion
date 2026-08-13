# SPDX-License-Identifier: Apache-2.0
"""
Physical correction and conservation post-processing modules for DINO-Fusion.

Enforces physical constraints (e.g., non-negativity for salinity/tracer fields
and global ocean heat content conservation) on unstructured 3D token sequences.
"""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn


class BaseCorrector(nn.Module):
    """
    Base class for physical token sequence correctors.
    """
    def __init__(self, var_id_map: dict):
        """
        Args:
            var_id_map: Mapping of variable names to integer variable IDs 
                        (e.g., {'soce': 0, 'toce': 1, 'ssh': 2}).
        """
        super().__init__()
        self.var_id_map = var_id_map

    def forward(
        self, 
        pred_values: torch.Tensor, 
        input_values: torch.Tensor, 
        coords_4d: torch.Tensor, 
        var_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_values: Predicted physical scalar values [Batch, N_tokens, 1]
            input_values: Previous state physical scalar values [Batch, N_tokens, 1]
            coords_4d: Continuous coordinates [N_tokens, 4] -> (x, y, z_sphere, depth_meters)
            var_ids: Physical variable ID tags per token [N_tokens]
        
        Returns:
            Corrected physical scalar values [Batch, N_tokens, 1]
        """
        raise NotImplementedError


class NonNegativeCorrector(BaseCorrector):
    """
    Applies ReLU physical boundaries to non-negative ocean state variables 
    (such as salinity 'soce' or boundary tracer concentrations).
    """
    def __init__(self, non_negative_vars: List[str], var_id_map: dict):
        super().__init__(var_id_map)
        self.non_neg_var_ids = [
            self.var_id_map[var_name] for var_name in non_negative_vars if var_name in self.var_id_map
        ]

    def forward(
        self, 
        pred_values: torch.Tensor, 
        input_values: torch.Tensor, 
        coords_4d: torch.Tensor, 
        var_ids: torch.Tensor
    ) -> torch.Tensor:
        if not self.non_neg_var_ids:
            return pred_values

        corrected_values = pred_values.clone()
        
        # 1. Create a boolean mask for non-negative variable types
        mask = torch.zeros_like(var_ids, dtype=torch.bool)
        for v_id in self.non_neg_var_ids:
            mask = mask | (var_ids == v_id)

        # 2. Expand mask shape to match 3D [B, N, 1] for broadcasting
        if mask.dim() == 1:
            mask = mask.unsqueeze(0).unsqueeze(-1)
        elif mask.dim() == 2:
            mask = mask.unsqueeze(-1)

        # 3. Apply physical zero floor to non-negative variables only
        corrected_values = torch.where(
            mask,
            torch.relu(corrected_values),
            corrected_values
        )
        
        return corrected_values


class OceanHeatCorrector(BaseCorrector):
    """
    Enforces ocean heat conservation across discrete timesteps.- Not Applicable for current dataset
    
    Adjusts predicted 3D potential temperature ('toce') tokens so that the global 
    ocean heat integral matches:
        HC_expected = HC_previous + (Surface_Heat_Flux + Geothermal_Heat_Flux) * dt
    """
    def __init__(
        self, 
        var_id_map: dict, 
        temp_var_name: str = "toce",
        flux_var_name: str = "hfds",
        rho_0: float = 1025.0,  # Reference ocean density (kg/m^3)
        c_p: float = 3996.0,    # Specific heat capacity of seawater (J / kg K)
        seconds_per_step: float = 86400.0  # Time delta in seconds (1 day)
    ):
        super().__init__(var_id_map)
        self.temp_var_id = self.var_id_map.get(temp_var_name, 1)
        self.flux_var_id = self.var_id_map.get(flux_var_name, None)
        self.rho_0 = rho_0
        self.c_p = c_p
        self.seconds_per_step = seconds_per_step

    def _compute_heat_content(
        self, 
        temp_tokens: torch.Tensor, 
        cell_volumes: torch.Tensor
    ) -> torch.Tensor:
        """
        Integrates global Ocean Heat Content (OHC) in Joules:
        OHC = sum( rho_0 * c_p * T * V_cell )
        """
        # temp_tokens: [Batch, N_temp, 1], cell_volumes: [N_temp, 1]
        ohc = torch.sum(self.rho_0 * self.c_p * temp_tokens * cell_volumes.unsqueeze(0), dim=1)
        return ohc

    def forward(
        self, 
        pred_values: torch.Tensor, 
        input_values: torch.Tensor, 
        coords_4d: torch.Tensor, 
        var_ids: torch.Tensor,
        cell_volumes: Optional[torch.Tensor] = None,
        surface_areas: Optional[torch.Tensor] = None,
        geothermal_flux: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Corrects temperature field tokens to preserve total ocean enthalpy.
        """
        if cell_volumes is None or surface_areas is None:
            # If volumetric cell weights are not provided, skip conservation step
            return pred_values

        temp_mask = (var_ids == self.temp_var_id)
        if not temp_mask.any():
            return pred_values

        corrected_values = pred_values.clone()

        # Isolate temperature tokens and associated cell volume weights
        T_input = input_values[:, temp_mask, :]  # [Batch, N_temp, 1]
        T_pred = pred_values[:, temp_mask, :]    # [Batch, N_temp, 1]
        v_weights = cell_volumes[temp_mask]      # [N_temp, 1]

        # 1. Compute baseline Ocean Heat Content (t0) and initial predicted OHC (t1)
        ohc_t0 = self._compute_heat_content(T_input, v_weights)
        ohc_t1 = self._compute_heat_content(T_pred, v_weights)

        # 2. Compute expected heat influx from surface boundary condition (hfds)
        d_ohc_expected = torch.zeros_like(ohc_t0)
        if self.flux_var_id is not None:
            flux_mask = (var_ids == self.flux_var_id)
            if flux_mask.any():
                surface_flux = input_values[:, flux_mask, :]  # [Batch, N_flux, 1]
                s_weights = surface_areas[flux_mask]          # [N_flux, 1]
                total_surface_power = torch.sum(surface_flux * s_weights.unsqueeze(0), dim=1)  # Watts [J/s]
                d_ohc_expected += total_surface_power * self.seconds_per_step

        # 3. Add geothermal heat flux contribution if available
        if geothermal_flux is not None:
            d_ohc_expected += geothermal_flux * self.seconds_per_step

        # 4. Global conservation adjustment ratio
        ohc_target = ohc_t0 + d_ohc_expected
        correction_ratio = ohc_target / (ohc_t1 + 1e-8)  # [Batch, 1]

        # 5. Rescale predicted temperature tokens
        T_corrected = T_pred * correction_ratio.unsqueeze(-1)
        corrected_values[:, temp_mask, :] = T_corrected

        return corrected_values


class Correctors(nn.Module):
    """
    Sequential pipeline manager executing physical state corrections on 3D token streams.
    """
    def __init__(
        self,
        var_id_map: dict,
        non_negative_vars: Optional[List[str]] = None,
        enable_heat_corrector: bool = True,
        seconds_per_step: float = 86400.0
    ):
        super().__init__()
        correctors: List[BaseCorrector] = []

        if non_negative_vars:
            correctors.append(
                NonNegativeCorrector(non_negative_vars=non_negative_vars, var_id_map=var_id_map)
            )

        if enable_heat_corrector:
            correctors.append(
                OceanHeatCorrector(var_id_map=var_id_map, seconds_per_step=seconds_per_step)
            )

        self.correctors = nn.ModuleList(correctors)

    def forward(
        self, 
        pred_values: torch.Tensor, 
        input_values: torch.Tensor, 
        coords_4d: torch.Tensor, 
        var_ids: torch.Tensor,
        cell_volumes: Optional[torch.Tensor] = None,
        surface_areas: Optional[torch.Tensor] = None,
        geothermal_flux: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Applies configured physical correctors sequentially to output predictions.
        """
        out_values = pred_values
        for corrector in self.correctors:
            if isinstance(corrector, OceanHeatCorrector):
                out_values = corrector(
                    pred_values=out_values,
                    input_values=input_values,
                    coords_4d=coords_4d,
                    var_ids=var_ids,
                    cell_volumes=cell_volumes,
                    surface_areas=surface_areas,
                    geothermal_flux=geothermal_flux
                )
            else:
                out_values = corrector(
                    pred_values=out_values,
                    input_values=input_values,
                    coords_4d=coords_4d,
                    var_ids=var_ids
                )
        return out_values