# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn as nn
import numpy as np
import os
import tempfile
from diffusers import DDPMScheduler

# Import custom repository modules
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
    model = PerceiverDiffusion(
        num_variable_types=len(var_id_map),
        embedding_dim=64,    # Lightweight for quick test execution
        num_latents=32,
        latent_dim=128,
        depth=2
    )
    return model


# =============================================================================
# 1. ARCHITECTURE & GRID INVARIANCE STRESS TESTS
# =============================================================================

@pytest.mark.parametrize("batch_size, n_tokens", [
    (1, 100),
    (2, 512),
    (1, 333),    # Odd prime token counts (tests irregular spatial sub-grids)
])
def test_perceiver_diffusion_variable_shapes(setup_perceiver_model, batch_size, n_tokens):
    """
    Stress-tests grid invariance: Ensures PerceiverIO handles dynamic token lengths,
    varying batch sizes, and odd spatial sub-grid shapes without throwing shape errors.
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
    assert not torch.isnan(pred_noise).any(), "NaN detected in forward pass output!"
    assert not torch.isinf(pred_noise).any(), "Inf detected in forward pass output!"


def test_gradient_flow_and_backprop(setup_perceiver_model):
    """
    Stress-tests the autograd graph: Ensures gradients propagate to ALL trainable parameters
    including coordinate embeddings, latent vectors, and variable ID embeddings.
    """
    model = setup_perceiver_model
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    noisy_vals = torch.randn(2, 256, 1, requires_grad=True)
    coords_4d = torch.randn(2, 256, 4)
    var_ids = torch.randint(0, 3, (2, 256))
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
# 2. CONFIG LOADER & DATASET TOKENIZATION & STRUCTURED SLICING TESTS
# =============================================================================

def test_yaml_config_loader_integration():
    """Verifies that load_config_from_yaml successfully overrides config values."""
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


def test_grid_invariant_dataset_loading():
    """Verifies GridInvariantTokenDataset correctly loads actual data from disk and maps mesh mask coordinates."""
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Actual dataset directory not found at {data_dir}; disk-backed dataset test requires actual data.")

    config = GridInvariantTrainingConfig()
    if not os.path.exists(config.mesh_mask_path):
        raise FileNotFoundError(f"Mesh mask file not found at {config.mesh_mask_path}.")

    var_id_map = {"soce": 0, "toce": 1, "ssh": 2}
    
    print(f"\n[Test Setup] Loading GridContext from mesh mask: {config.mesh_mask_path}")
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    
    print(f"Loaded GridContext shapes -> Lat: {grid_ctx.lat.shape}, Lon: {grid_ctx.lon.shape}, Depths: {grid_ctx.depths.shape}")
    assert grid_ctx.lat.shape == (199, 62), f"Expected latitude shape (199, 62), got {grid_ctx.lat.shape}"
    assert grid_ctx.lon.shape == (199, 62), f"Expected longitude shape (199, 62), got {grid_ctx.lon.shape}"

    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=2,         
        subsample_tokens=128    
    )

    assert len(dataset) == 2, "Dataset length mismatch!"
    sample_vals, coords_4d, var_ids = dataset[0]

    assert sample_vals.shape == (128, 1), f"Expected sample values shape (128, 1), got {sample_vals.shape}"
    assert coords_4d.shape == (128, 4), f"Expected coordinates shape (128, 4), got {coords_4d.shape}"
    assert var_ids.shape == (128,), f"Expected variable IDs shape (128,), got {var_ids.shape}"


def test_grid_invariant_dataset_structured_slicing():
    """
    Thoroughly tests the structured slicing operation using real disk data:
    Verifies that supplying a `fields` slice dictionary correctly reduces vertical depth dimensions,
    synchronizes coordinate tensors, and drops the total token count relative to un-sliced data.
    """
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Actual dataset directory not found at {data_dir}; structured slicing test requires actual data.")

    config = GridInvariantTrainingConfig()
    if not os.path.exists(config.mesh_mask_path):
        raise FileNotFoundError(f"Mesh mask file not found at {config.mesh_mask_path}.")

    var_id_map = {"soce": 0, "toce": 1, "ssh": 2}
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)

    # 1. Initialize full-resolution dataset (no slicing)
    dataset_full = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=1,
        subsample_tokens=None,
        fields=None
    )
    tokens_full = dataset_full.full_coords_4d.shape[0]

    # 2. Initialize sliced dataset using DINO-Fusion depth strides
    fields_slicing = {
        "toce": slice(0, -1, 2),
        "soce": slice(0, -1, 2),
    }
    dataset_sliced = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=1,
        subsample_tokens=None,
        fields=fields_slicing
    )
    tokens_sliced = dataset_sliced.full_coords_4d.shape[0]

    print(f"\n[Slicing Test Verification] Un-sliced total tokens: {tokens_full}")
    print(f"[Slicing Test Verification] Sliced total tokens: {tokens_sliced}")

    # Assertions
    assert tokens_sliced < tokens_full, "Structured slicing failed to reduce the total token count!"
    
    # Check item retrieval shape alignment with slicing
    sample_vals, coords_4d, var_ids = dataset_sliced[0]
    assert sample_vals.shape == (tokens_sliced, 1), f"Expected ({tokens_sliced}, 1), got {sample_vals.shape}"
    assert coords_4d.shape == (tokens_sliced, 4), f"Expected ({tokens_sliced}, 4), got {coords_4d.shape}"
    assert var_ids.shape == (tokens_sliced,), f"Expected ({tokens_sliced},), got {var_ids.shape}"


# =============================================================================
# 3. LOSS FUNCTION & DYNAMIC MASKING TESTS
# =============================================================================

def test_dynamic_masked_loss_running_var_update():
    """Verifies that running variance buffers update smoothly during training and remain static during eval."""
    loss_fn = DynamicMaskedLoss(num_variable_types=3, hidden_dim=64, alpha=0.9)
    initial_var = loss_fn.running_variance_scale.clone()

    pred = torch.randn(4, 128, 1)
    target = torch.randn(4, 128, 1) * 5.0  
    coords_4d = torch.randn(4, 128, 4)
    var_ids = torch.randint(0, 3, (4, 128))

    loss_fn.train()
    _ = loss_fn(pred, target, coords_4d, var_ids)
    updated_var = loss_fn.running_variance_scale.clone()
    
    assert not torch.equal(initial_var, updated_var), "Running variance buffer failed to update during train step!"

    loss_fn.eval()
    _ = loss_fn(pred, target, coords_4d, var_ids)
    assert torch.equal(updated_var, loss_fn.running_variance_scale), "Running variance changed during eval step!"


# =============================================================================
# 4. REAL DATA END-TO-END PIPELINE & CORRECTORS INTEGRATION TEST
# =============================================================================

@pytest.mark.parametrize("data_dir", [
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
])
def test_config_driven_end_to_end_pipeline_with_correctors(setup_perceiver_model, var_id_map, data_dir):
    """
    Executes a complete end-to-end integration test with real disk data:
    1. Instantiates configuration defaults.
    2. Loads real disk-backed dataset via GridContext mapped from mesh_mask.nc using structured slicing.
    3. Performs forward/backward training optimization steps.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Actual data directory not found at {data_dir}; E2E pipeline test requires actual data.")

    config = GridInvariantTrainingConfig()
    config.var_id_map = var_id_map

    if not os.path.exists(config.mesh_mask_path):
        raise FileNotFoundError(f"Mesh mask file not found at {config.mesh_mask_path}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = setup_perceiver_model.to(device)
    model.train()

    print(f"\n[E2E Pipeline] Initializing GridContext from mesh mask: {config.mesh_mask_path}")
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)

    # Initialize dataset with structured slicing enabled
    fields_slicing = {"toce": slice(0, -1, 2), "soce": slice(0, -1, 2)}
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,  
        var_id_map=config.var_id_map,
        num_samples=2,         
        subsample_tokens=256,
        fields=fields_slicing
    )

    assert len(dataset) > 0, "Dataset loaded zero samples!"
    sample_vals, coords_4d, var_ids = dataset[0]

    # Setup training components
    noise_scheduler = DDPMScheduler(num_train_timesteps=config.num_train_timesteps)
    loss_fn = DynamicMaskedLoss(num_variable_types=len(config.var_id_map), hidden_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # Execute training step
    optimizer.zero_grad()
    clean_vals = sample_vals.unsqueeze(0).to(device)         # [Batch=1, N_tokens, 1]
    batch_coords = coords_4d.unsqueeze(0).to(device)         # [Batch=1, N_tokens, 4]
    batch_var_ids = var_ids.unsqueeze(0).to(device)          # [Batch=1, N_tokens]

    noise = torch.randn_like(clean_vals)
    timesteps = torch.randint(0, config.num_train_timesteps, (1,), device=device).long()
    noisy_vals = noise_scheduler.add_noise(clean_vals, noise, timesteps)

    pred_noise = model(
        noisy_values=noisy_vals,
        coords_4d=batch_coords,
        var_ids=batch_var_ids,
        timesteps=timesteps
    )

    loss = loss_fn(pred_noise, noise, coords_4d=batch_coords, var_ids=batch_var_ids)
    loss.backward()
    optimizer.step()

    assert not torch.isnan(loss), "Training loss returned NaN during E2E run!"
    print(f"[E2E Pipeline Test] Success! Training step completed with structured slicing. Loss: {loss.item():.4f}")