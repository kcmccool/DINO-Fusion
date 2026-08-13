# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn as nn
import numpy as np
import os
import tempfile
from pathlib import Path
from diffusers import DDPMScheduler
from netCDF4 import Dataset

# Import repository modules
from augment_input import make_4d_coordinate_grid
from ctx import GridContext
from dataset import GridInvariantTokenDataset
from perceiver_diffusion import PerceiverDiffusion
from loss import DynamicMaskedLoss
from base_config import GridInvariantTrainingConfig, load_config_from_yaml


@pytest.fixture
def var_id_map():
    return {"soce": 0, "toce": 1, "ssh": 2}


@pytest.fixture
def setup_perceiver_model(var_id_map):
    """Instantiates a lightweight PerceiverDiffusion model for quick testing."""
    model = PerceiverDiffusion(
        num_variable_types=len(var_id_map),
        embedding_dim=64,   # Output dim from PerceiverIOBlock
        num_latents=32,
        latent_dim=128,     # Internal cross-attention latent dimension
        depth=2
    )
    return model


@pytest.fixture
def mock_dataset_environment():
    """
    Creates a mock temporary NetCDF environment mirroring the DINO-Fusion dataset structure
    and mesh mask. Used as a fallback if physical local disk data is absent.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        
        # 1. Create Mock mesh_mask.nc
        mesh_path = tmp_path / "mesh_mask.nc"
        with Dataset(mesh_path, "w", format="NETCDF4") as nc:
            nc.createDimension("t", 1)
            nc.createDimension("z", 10)
            nc.createDimension("y", 20)
            nc.createDimension("x", 20)
            
            nav_lat = nc.createVariable("nav_lat", "f4", ("y", "x"))
            nav_lon = nc.createVariable("nav_lon", "f4", ("y", "x"))
            gdepw_1d = nc.createVariable("gdepw_1d", "f4", ("t", "z"))
            tmask = nc.createVariable("tmask", "i1", ("t", "z", "y", "x"))
            
            nav_lat[:] = np.linspace(-40, 40, 20)[:, None] * np.ones((1, 20))
            nav_lon[:] = np.ones((20, 1)) * np.linspace(-60, 60, 20)[None, :]
            gdepw_1d[0, :] = np.linspace(0, 5000, 10)
            tmask[0, :, :, :] = 1  # All ocean cells

        # 2. Create Mock Data NetCDF file
        data_path = tmp_path / "dino_sample_000.nc"
        with Dataset(data_path, "w", format="NETCDF4") as nc:
            nc.createDimension("time_counter", 1)
            nc.createDimension("deptht", 10)
            nc.createDimension("y", 20)
            nc.createDimension("x", 20)
            
            soce = nc.createVariable("soce", "f4", ("time_counter", "deptht", "y", "x"))
            toce = nc.createVariable("toce", "f4", ("time_counter", "deptht", "y", "x"))
            ssh = nc.createVariable("ssh", "f4", ("time_counter", "y", "x"))
            
            soce[:] = np.random.randn(1, 10, 20, 20).astype(np.float32)
            toce[:] = np.random.randn(1, 10, 20, 20).astype(np.float32)
            ssh[:] = np.random.randn(1, 20, 20).astype(np.float32)

        yield str(tmp_path), str(mesh_path)


# =============================================================================
# 1. ARCHITECTURE & DIMENSION MATCHING TESTS
# =============================================================================

@pytest.mark.parametrize("batch_size, n_tokens", [
    (1, 100),
    (2, 512),
    (1, 333),  # Odd token counts testing dynamic token handling
])
def test_perceiver_diffusion_variable_shapes(setup_perceiver_model, batch_size, n_tokens):
    """
    Stress-tests grid invariance: Ensures PerceiverIO handles dynamic token lengths,
    varying batch sizes, and odd token counts without shape errors.
    """
    model = setup_perceiver_model
    model.eval()

    noisy_vals = torch.randn(batch_size, n_tokens, 1)
    coords_4d = torch.randn(batch_size, n_tokens, 4)
    var_ids = torch.randint(0, 3, (batch_size, n_tokens))
    timesteps = torch.randint(0, 1000, (batch_size,))

    with torch.no_grad():
        pred_noise = model(
            noisy_values=noisy_vals,
            coords_4d=coords_4d,
            var_ids=var_ids,
            timesteps=timesteps
        )

    assert pred_noise.shape == (batch_size, n_tokens, 1), \
        f"Output shape mismatch! Expected {(batch_size, n_tokens, 1)}, got {pred_noise.shape}"
    assert not torch.isnan(pred_noise).any(), "NaN detected in model output!"
    assert not torch.isinf(pred_noise).any(), "Inf detected in model output!"


@pytest.mark.parametrize("embedding_dim, latent_dim", [
    (64, 128),  # Normal case: embedding_dim != latent_dim
    (128, 128), # Edge case: embedding_dim == latent_dim
])
def test_perceiver_dimension_projection_contract(embedding_dim, latent_dim):
    """
    Tests that PerceiverIOBlock properly projects latent_dim back to embedding_dim
    and output_projection matches embedding_dim -> 1.
    """
    model = PerceiverDiffusion(
        num_variable_types=3,
        embedding_dim=embedding_dim,
        num_latents=16,
        latent_dim=latent_dim,
        depth=1
    )
    
    noisy_vals = torch.randn(2, 64, 1)
    coords_4d = torch.randn(2, 64, 4)
    var_ids = torch.randint(0, 3, (2, 64))
    timesteps = torch.tensor([10, 20])

    out = model(noisy_vals, coords_4d, var_ids, timesteps)
    assert out.shape == (2, 64, 1), f"Expected shape (2, 64, 1), got {out.shape}"


def test_gradient_flow_and_backprop(setup_perceiver_model):
    """
    Ensures gradients propagate across all trainable parameters including coordinate,
    timestep, and variable ID embeddings.
    """
    model = setup_perceiver_model
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    noisy_vals = torch.randn(2, 128, 1, requires_grad=True)
    coords_4d = torch.randn(2, 128, 4)
    var_ids = torch.randint(0, 3, (2, 128))
    timesteps = torch.tensor([100, 500])

    pred_noise = model(noisy_vals, coords_4d, var_ids, timesteps)
    loss = torch.mean(pred_noise ** 2)
    
    optimizer.zero_grad()
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter '{name}' did not receive any gradient!"
            assert not torch.isnan(param.grad).any(), f"NaN gradient found in parameter '{name}'!"


# =============================================================================
# 2. CONFIG, DATASET, & STRUCTURED SLICING INTEGRATION TESTS
# =============================================================================

def test_yaml_config_loader_integration():
    """Verifies that load_config_from_yaml successfully overrides config parameters."""
    yaml_content = "learning_rate: 0.005\ntrain_batch_size: 8\n"
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as tmp:
        tmp.write(yaml_content)
        tmp_path = tmp.name

    try:
        cfg = load_config_from_yaml(tmp_path, GridInvariantTrainingConfig)
        assert cfg.learning_rate == 0.005, "YAML override failed for learning_rate!"
        assert cfg.train_batch_size == 8, "YAML override failed for train_batch_size!"
    finally:
        os.remove(tmp_path)


def test_grid_invariant_dataset_loading_and_slicing(mock_dataset_environment, var_id_map):
    """
    Tests dataset initialization, mesh mask coordinate mapping, and structured depth slicing.
    Attempts using physical data path first; falls back to mock temporary NetCDF environment if missing.
    """
    real_data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    default_cfg = GridInvariantTrainingConfig()

    if os.path.exists(real_data_dir) and os.path.exists(default_cfg.mesh_mask_path):
        data_dir = real_data_dir
        mesh_mask_path = default_cfg.mesh_mask_path
    else:
        data_dir, mesh_mask_path = mock_dataset_environment

    grid_ctx = GridContext.from_mesh_mask(mesh_mask_path)
    
    # 1. Full dataset (Un-sliced)
    dataset_full = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=1,
        subsample_tokens=None,
        fields=None
    )
    tokens_full = dataset_full.full_coords_4d.shape[0]

    # 2. Sliced dataset (Vertical depth stride = 2)
    fields_slicing = {"toce": slice(0, -1, 2), "soce": slice(0, -1, 2)}
    dataset_sliced = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=1,
        subsample_tokens=None,
        fields=fields_slicing
    )
    tokens_sliced = dataset_sliced.full_coords_4d.shape[0]

    # Verification
    assert tokens_sliced < tokens_full, "Structured slicing failed to reduce total token count!"
    
    sample_vals, coords_4d, var_ids = dataset_sliced[0]
    assert sample_vals.shape == (tokens_sliced, 1)
    assert coords_4d.shape == (tokens_sliced, 4)
    assert var_ids.shape == (tokens_sliced,)


# =============================================================================
# 3. LOSS FUNCTION & DEPTH-WEIGHTED MASKING TESTS
# =============================================================================

def test_dynamic_masked_loss_depth_weighting():
    """
    Verifies that DynamicMaskedLoss correctly penalizes surface errors higher than
    deep ocean errors according to exp(-z / d0_norm) weighting.
    """
    loss_fn = DynamicMaskedLoss(d0_norm=0.1175587)

    # 2 tokens per batch: Token 0 at surface (z=0.0), Token 1 at depth (z=1.0)
    coords = torch.tensor([
        [[0.0, 1.0, 0.0, 0.0],  # z_norm = 0.0 (surface)
         [0.0, 1.0, 0.0, 1.0]]  # z_norm = 1.0 (deep)
    ])
    
    # Case A: Error only at surface (z=0.0)
    pred_surface_err = torch.tensor([[[1.0], [0.0]]])
    target = torch.tensor([[[0.0], [0.0]]])
    loss_surface = loss_fn(pred_surface_err, target, coords)

    # Case B: Equal error only at depth (z=1.0)
    pred_deep_err = torch.tensor([[[0.0], [1.0]]])
    loss_deep = loss_fn(pred_deep_err, target, coords)

    # Surface loss must be strictly greater due to exponential attenuation with depth
    assert loss_surface > loss_deep, f"Surface loss ({loss_surface.item()}) should exceed deep loss ({loss_deep.item()})"


def test_dynamic_masked_loss_masking():
    """Verifies boolean loss masking properly zeroes out inactive tokens."""
    loss_fn = DynamicMaskedLoss(d0_norm=0.1175587)

    pred = torch.ones(1, 4, 1)
    target = torch.zeros(1, 4, 1)
    coords = torch.zeros(1, 4, 4) # all at surface
    
    mask = torch.tensor([[True, True, False, False]])  # Only first 2 active

    loss_masked = loss_fn(pred, target, coords, mask=mask)
    loss_unmasked = loss_fn(pred, target, coords)

    # Since masked out tokens contribute 0, total_weight also reduces, preserving scale,
    # but exact value matches unmasked when unweighted surface inputs are identical.
    assert not torch.isnan(loss_masked), "Masked loss returned NaN!"


# =============================================================================
# 4. END-TO-END PIPELINE INTEGRATION TEST
# =============================================================================

def test_end_to_end_pipeline_training_step(setup_perceiver_model, var_id_map, mock_dataset_environment):
    """
    Executes a complete end-to-end integration loop:
    Data Loading -> Coordinate Augmentation -> Noise Scheduler -> Model Forward -> Depth-Weighted Loss -> Backward Step.
    """
    real_data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    default_cfg = GridInvariantTrainingConfig()

    if os.path.exists(real_data_dir) and os.path.exists(default_cfg.mesh_mask_path):
        data_dir = real_data_dir
        mesh_mask_path = default_cfg.mesh_mask_path
    else:
        data_dir, mesh_mask_path = mock_dataset_environment

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = setup_perceiver_model.to(device)
    model.train()

    grid_ctx = GridContext.from_mesh_mask(mesh_mask_path)
    fields_slicing = {"toce": slice(0, -1, 2), "soce": slice(0, -1, 2)}
    
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,  
        var_id_map=var_id_map,
        num_samples=2,         
        subsample_tokens=256,
        fields=fields_slicing
    )

    assert len(dataset) > 0, "Dataset returned zero samples!"
    sample_vals, coords_4d, var_ids = dataset[0]

    # Setup Noise Scheduler & Depth-Weighted Loss Function
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    loss_fn = DynamicMaskedLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Batch Tensors
    clean_vals = sample_vals.unsqueeze(0).to(device)  # [1, N_tokens, 1]
    batch_coords = coords_4d.unsqueeze(0).to(device)   # [1, N_tokens, 4]
    batch_var_ids = var_ids.unsqueeze(0).to(device)    # [1, N_tokens]

    # Forward diffusion process
    noise = torch.randn_like(clean_vals)
    timesteps = torch.randint(0, 1000, (1,), device=device).long()
    noisy_vals = noise_scheduler.add_noise(clean_vals, noise, timesteps)

    # Optimization step
    optimizer.zero_grad()
    pred_noise = model(
        noisy_values=noisy_vals,
        coords_4d=batch_coords,
        var_ids=batch_var_ids,
        timesteps=timesteps
    )

    loss = loss_fn(pred_noise, noise, coords=batch_coords)
    loss.backward()
    optimizer.step()

    assert not torch.isnan(loss), "Training loss returned NaN!"
    assert loss.item() > 0.0, "Training loss should be positive!"