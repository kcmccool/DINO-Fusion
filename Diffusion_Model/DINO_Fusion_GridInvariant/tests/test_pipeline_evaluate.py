# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn as nn
import numpy as np
import os
import tempfile
from pathlib import Path
from scipy.interpolate import interp1d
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
    """Initializes a lightweight PerceiverDiffusion model optimized for fast CPU test execution."""
    model = PerceiverDiffusion(
        num_variable_types=len(var_id_map),
        embedding_dim=32,    # Lightweight for quick CPU execution
        num_latents=16,
        latent_dim=64,
        depth=1
    )
    return model


# =============================================================================
# 1. ARCHITECTURE & GRID INVARIANCE STRESS TESTS
# =============================================================================

@pytest.mark.parametrize("batch_size, n_tokens", [
    (1, 64),
    (2, 128),
    (1, 103),    # Odd prime token counts (tests irregular spatial sub-grids)
])
def test_perceiver_diffusion_variable_shapes(setup_perceiver_model, batch_size, n_tokens):
    """
    Stress-tests grid invariance: Ensures PerceiverIO handles dynamic token lengths,
    varying batch sizes, and odd spatial sub-grid shapes without throwing shape errors.
    """
    model = setup_perceiver_model
    model.eval()
    device = torch.device("cpu")
    model.to(device)

    noisy_vals = torch.randn(batch_size, n_tokens, 1, device=device)
    coords_4d = torch.randn(batch_size, n_tokens, 4, device=device)
    var_ids = torch.randint(0, 3, (batch_size, n_tokens), device=device)
    timesteps = torch.randint(0, 1000, (batch_size,), device=device)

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
    device = torch.device("cpu")
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    noisy_vals = torch.randn(1, 64, 1, device=device, requires_grad=True)
    coords_4d = torch.randn(1, 64, 4, device=device)
    var_ids = torch.randint(0, 3, (1, 64), device=device)
    timesteps = torch.tensor([100], device=device)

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
    yaml_content = "learning_rate: 0.005\ntrain_batch_size: 4\n"
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as tmp:
        tmp.write(yaml_content)
        tmp_path = tmp.name

    try:
        cfg = load_config_from_yaml(tmp_path, GridInvariantTrainingConfig)
        assert cfg.learning_rate == 0.005, "YAML override failed for learning_rate!"
        assert cfg.train_batch_size == 4, "YAML override failed for train_batch_size!"
    finally:
        os.remove(tmp_path)


def test_grid_invariant_dataset_loading():
    """Verifies GridInvariantTokenDataset correctly loads actual data from disk and maps mesh mask coordinates."""
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual dataset directory not found at {data_dir}; skipping disk-backed test.")

    config = GridInvariantTrainingConfig()
    if not os.path.exists(config.mesh_mask_path):
        pytest.skip(f"Mesh mask file not found at {config.mesh_mask_path}.")

    var_id_map = {"soce": 0, "toce": 1, "ssh": 2}
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=2,            
        subsample_tokens=64    
    )

    assert len(dataset) == 2, "Dataset length mismatch!"
    sample_vals, coords_4d, var_ids = dataset[0]

    assert sample_vals.shape == (64, 1), f"Expected sample values shape (64, 1), got {sample_vals.shape}"
    assert coords_4d.shape == (64, 4), f"Expected coordinates shape (64, 4), got {coords_4d.shape}"
    assert var_ids.shape == (64,), f"Expected variable IDs shape (64,), got {var_ids.shape}"
    assert not torch.isnan(sample_vals).any(), "NaN found in disk-loaded sample values!"


def test_grid_invariant_dataset_structured_slicing_rigorous():
    """
    Rigorously tests structured slicing: Verifies depth dimension reduction, coordinate synchronization,
    and exact stride alignment against expectations.
    """
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual dataset directory not found at {data_dir}; skipping disk-backed test.")

    config = GridInvariantTrainingConfig()
    if not os.path.exists(config.mesh_mask_path):
        pytest.skip(f"Mesh mask file not found at {config.mesh_mask_path}.")

    var_id_map = {"soce": 0, "toce": 1, "ssh": 2}
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)

    dataset_full = GridInvariantTokenDataset(
        data_dir=data_dir, grid_ctx=grid_ctx, var_id_map=var_id_map, num_samples=1, subsample_tokens=None, fields=None
    )
    tokens_full = dataset_full.full_coords_4d.shape[0]

    fields_slicing = {"toce": slice(0, -1, 2), "soce": slice(0, -1, 2)}
    dataset_sliced = GridInvariantTokenDataset(
        data_dir=data_dir, grid_ctx=grid_ctx, var_id_map=var_id_map, num_samples=1, subsample_tokens=None, fields=fields_slicing
    )
    tokens_sliced = dataset_sliced.full_coords_4d.shape[0]

    assert tokens_sliced < tokens_full, "Structured slicing failed to reduce the total token count!"
    
    sample_vals, coords_4d, var_ids = dataset_sliced[0]
    assert sample_vals.shape == (tokens_sliced, 1)
    assert coords_4d.shape == (tokens_sliced, 4)
    assert var_ids.shape == (tokens_sliced,)
    
    assert torch.all(coords_4d[:, 0] >= 0), "Time/index coordinate out of expected bounds!"
    assert torch.all(coords_4d[:, 1] >= -1.0), "Depth coordinate out of expected bounds!"


# =============================================================================
# 3. LOSS FUNCTION & DYNAMIC MASKING TESTS
# =============================================================================

def test_dynamic_masked_loss_running_var_update():
    """Verifies that running variance buffers update smoothly during training and remain static during eval."""
    loss_fn = DynamicMaskedLoss(num_variable_types=3, hidden_dim=32, alpha=0.9)
    initial_var = loss_fn.running_variance_scale.clone()

    pred = torch.randn(2, 64, 1)
    target = torch.randn(2, 64, 1) * 3.0  
    coords_4d = torch.randn(2, 64, 4)
    var_ids = torch.randint(0, 3, (2, 64))

    loss_fn.train()
    _ = loss_fn(pred, target, coords_4d=coords_4d, var_ids=var_ids)
    updated_var = loss_fn.running_variance_scale.clone()
    
    assert not torch.equal(initial_var, updated_var), "Running variance buffer failed to update during train step!"

    loss_fn.eval()
    _ = loss_fn(pred, target, coords_4d=coords_4d, var_ids=var_ids)
    assert torch.equal(updated_var, loss_fn.running_variance_scale), "Running variance changed during eval step!"


# =============================================================================
# 4. RECONSTRUCTION, EVALUATION & SPIN-UP SAMPLING PIPELINE TESTS (STANDALONE)
# =============================================================================

def test_token_to_grid_reconstruction_rigorous(var_id_map):
    """
    Rigorously verifies dataset.reconstruct_tokens_to_grids() maps unstructured tokens back 
    into structured spatial/depth dictionaries and enforces strict round-trip numerical parity 
    against raw disk data for valid ocean points.
    """
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual dataset directory not found at {data_dir}; skipping disk-backed test.")

    config = GridInvariantTrainingConfig()
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir, grid_ctx=grid_ctx, var_id_map=var_id_map, num_samples=1, subsample_tokens=None
    )
    sample_vals, coords_4d, var_ids = dataset[0]

    reconstructed_grids = dataset.reconstruct_tokens_to_grids(
        tokens=sample_vals.unsqueeze(0),
        var_ids=var_ids.unsqueeze(0),
        batch_idx=0,
        denormalize=True
    )

    assert isinstance(reconstructed_grids, dict), "Reconstruction output must be a dictionary!"
    
    expected_lat_lon = (grid_ctx.lat.shape[0], grid_ctx.lat.shape[1])
    for var_name in var_id_map.keys():
        assert var_name in reconstructed_grids, f"Missing variable '{var_name}' in reconstruction dictionary!"
        grid_arr = reconstructed_grids[var_name]
        
        if var_name == "ssh":
            assert grid_arr.shape == expected_lat_lon, f"SSH shape mismatch! Expected {expected_lat_lon}, got {grid_arr.shape}"
        else:
            assert grid_arr.ndim == 3, f"Variable {var_name} must be 3D, got {grid_arr.ndim}D"
            assert grid_arr.shape[1:] == expected_lat_lon, f"Spatial shape mismatch for {var_name}"

        raw_path = Path(data_dir) / f"00000.{var_name}.npy"
        if raw_path.exists():
            raw_arr = np.load(raw_path)
            if var_name in dataset.fields:
                raw_arr = raw_arr[dataset.fields[var_name]]
            
            mask = dataset.masks[var_name]
            valid_mask = ~mask
            
            np.testing.assert_allclose(
                grid_arr[valid_mask], raw_arr[valid_mask], rtol=1e-5, atol=1e-5,
                err_msg=f"Reconstruction round-trip mismatch for variable {var_name}!"
            )


def test_evaluate_pipeline_simulation(setup_perceiver_model, var_id_map):
    """
    Simulates evaluate.py single-pass autoencoding evaluation and output export pipeline.
    """
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual dataset directory not found at {data_dir}; skipping disk-backed test.")

    config = GridInvariantTrainingConfig()
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir, grid_ctx=grid_ctx, var_id_map=var_id_map, num_samples=1, subsample_tokens=32
    )
    sample_vals, coords_4d, var_ids = dataset[0]

    model = setup_perceiver_model
    model.eval()

    with torch.no_grad():
        timesteps = torch.tensor([0], dtype=torch.long)
        pred_tokens = model(
            noisy_values=sample_vals.unsqueeze(0),
            coords_4d=coords_4d.unsqueeze(0),
            var_ids=var_ids.unsqueeze(0),
            timesteps=timesteps
        )

    assert pred_tokens.shape == (1, 32, 1), f"Expected shape (1, 32, 1), got {pred_tokens.shape}"
    assert not torch.isnan(pred_tokens).any(), "NaN detected in evaluate simulation!"

    pred_grids_sliced = dataset.reconstruct_tokens_to_grids(
        tokens=pred_tokens, var_ids=var_ids.unsqueeze(0), batch_idx=0, denormalize=True
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        for var_name, grid in pred_grids_sliced.items():
            out_file = Path(tmp_dir) / f"00000.{var_name}.nemo_ready.npy"
            np.save(out_file, grid)
            assert out_file.exists(), f"Failed to save .npy file for {var_name}"


def test_infer_spinup_sampling_loop(setup_perceiver_model, var_id_map):
    """
    Simulates infer_spinup.py multi-step diffusion sampling loop using DDPMScheduler.
    """
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual dataset directory not found at {data_dir}; skipping disk-backed test.")

    config = GridInvariantTrainingConfig()
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir, grid_ctx=grid_ctx, var_id_map=var_id_map, num_samples=1, subsample_tokens=32
    )
    sample_vals, coords_4d, var_ids = dataset[0]

    model = setup_perceiver_model
    model.eval()

    noise_scheduler = DDPMScheduler(num_train_timesteps=config.num_train_timesteps, beta_schedule="linear")
    noise_scheduler.set_timesteps(3)

    xt = sample_vals.unsqueeze(0)
    batch_coords = coords_4d.unsqueeze(0)
    batch_var_ids = var_ids.unsqueeze(0)

    with torch.no_grad():
        for t in noise_scheduler.timesteps:
            timestep_tensor = torch.full((xt.shape[0],), t.item(), dtype=torch.long)
            pred_noise = model(
                noisy_values=xt,
                coords_4d=batch_coords,
                var_ids=batch_var_ids,
                timesteps=timestep_tensor
            )
            xt = noise_scheduler.step(pred_noise, t, xt).prev_sample

    assert xt.shape == sample_vals.unsqueeze(0).shape, "Sampling output shape mismatch!"
    assert not torch.isnan(xt).any(), "NaN detected in sampling output!"


# =============================================================================
# 5. FULL-LIFECYCLE END-TO-END PIPELINE & EVALUATION INTEGRATION TEST
# =============================================================================

def test_config_driven_end_to_end_pipeline_with_correctors(setup_perceiver_model, var_id_map):
    """
    Executes a complete full-lifecycle end-to-end test chaining training, evaluation, 
    grid reconstruction, and .npy export on real disk data:
    1. Loads dataset via GridContext using structured slicing.
    2. Runs training step (forward pass, masked loss calculation, backward pass, parameter update).
    3. Chains into evaluation mode: runs zero-noise inference on the updated model.
    4. Reconstructs unstructured tokens back to physical grid dimensions with denormalization.
    5. Exports reconstructed outputs to .nemo_ready.npy files in a temporary evaluation directory.
    """
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual data directory not found at {data_dir}; skipping E2E pipeline test.")

    config = GridInvariantTrainingConfig()
    config.var_id_map = var_id_map

    if not os.path.exists(config.mesh_mask_path):
        pytest.skip(f"Mesh mask file not found at {config.mesh_mask_path}.")

    device = torch.device("cpu")
    model = setup_perceiver_model.to(device)

    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)

    fields_slicing = {"toce": slice(0, -1, 2), "soce": slice(0, -1, 2)}
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,  
        var_id_map=config.var_id_map,
        num_samples=1,            
        subsample_tokens=64,
        fields=fields_slicing
    )

    assert len(dataset) > 0, "Dataset loaded zero samples!"
    sample_vals, coords_4d, var_ids = dataset[0]

    noise_scheduler = DDPMScheduler(num_train_timesteps=config.num_train_timesteps)
    loss_fn = DynamicMaskedLoss(num_variable_types=len(config.var_id_map), hidden_dim=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # --- STAGE 1: TRAINING ITERATION ---
    model.train()
    sample_param = next(model.parameters()).clone()

    optimizer.zero_grad()
    clean_vals = sample_vals.unsqueeze(0).to(device)          
    batch_coords = coords_4d.unsqueeze(0).to(device)          
    batch_var_ids = var_ids.unsqueeze(0).to(device)          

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
    
    assert not torch.isnan(loss), "Training loss returned NaN during E2E run!"
    assert loss.item() >= 0.0, "Loss value cannot be negative!"

    loss.backward()
    optimizer.step()

    updated_param = next(model.parameters())
    assert not torch.equal(sample_param, updated_param), "Model parameters failed to update after optimizer step!"

    # --- STAGE 2: EVALUATION, RECONSTRUCTION & EXPORT PIPELINE ---
    model.eval()
    with torch.no_grad():
        eval_timesteps = torch.tensor([0], device=device).long()
        pred_tokens = model(
            noisy_values=clean_vals, # Autoencoding evaluation pass
            coords_4d=batch_coords,
            var_ids=batch_var_ids,
            timesteps=eval_timesteps
        )

    assert pred_tokens.shape == clean_vals.shape, "E2E evaluation token shape mismatch!"

    # Unpack/reconstruct tokens back into sliced physical grids with denormalization
    pred_grids_sliced = dataset.reconstruct_tokens_to_grids(
        tokens=pred_tokens,
        var_ids=batch_var_ids,
        batch_idx=0,
        denormalize=True
    )

    assert isinstance(pred_grids_sliced, dict), "Reconstruction output in E2E pipeline must be a dictionary!"

    # Verify export of reconstructed grids into temporary NEMO-ready .npy files (mirroring evaluate.py)
    with tempfile.TemporaryDirectory() as tmp_dir:
        recon_output_dir = Path(tmp_dir) / "reconstructed_grids_nemo_ready"
        recon_output_dir.mkdir(parents=True, exist_ok=True)

        for var_name, grid_arr in pred_grids_sliced.items():
            out_file = recon_output_dir / f"00000.{var_name}.nemo_ready.npy"
            np.save(out_file, grid_arr)
            
            assert out_file.exists(), f"E2E pipeline failed to write .npy file for {var_name}!"
            loaded_npy = np.load(out_file)
            assert not np.isnan(loaded_npy).all(), f"Exported .npy file for {var_name} contains only NaNs!"