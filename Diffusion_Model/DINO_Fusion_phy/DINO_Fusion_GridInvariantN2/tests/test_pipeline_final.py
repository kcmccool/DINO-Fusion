# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn as nn
import numpy as np
import os
from pathlib import Path
import sys
from diffusers import DDPMScheduler

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))
sys.path.append(str(current_dir.parent))

# Import repository modules
from DINO_Fusion_GridInvariantN2.ctx import GridContext
from DINO_Fusion_GridInvariantN2.features import construct_ocean_feature_tensor
from DINO_Fusion_GridInvariantN2.dataset import GridInvariantTokenDataset
from DINO_Fusion_GridInvariantN2.perceiver_diffusion import PerceiverDiffusion
from DINO_Fusion_GridInvariantN2.loss import DynamicMaskedLoss
from DINO_Fusion_GridInvariantN2.base_config import GridInvariantTrainingConfig, load_config_from_yaml


@pytest.fixture
def var_id_map():
    return {"toce": 0, "soce": 1}


@pytest.fixture
def base_config():
    return GridInvariantTrainingConfig()


@pytest.fixture
def real_dataset_paths(base_config):
    """Points strictly to the actual local disk dataset and mesh mask."""
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    mesh_mask_path = base_config.mesh_mask_path

    if not os.path.exists(data_dir) or not os.path.exists(mesh_mask_path):
        pytest.fail(f"Real dataset or mesh mask not found at configured paths!\nData: {data_dir}\nMesh: {mesh_mask_path}")

    print(f"\n[TEST_ENV] Using actual physical dataset at: {data_dir}")
    print(f"[TEST_ENV] Using actual mesh mask at: {mesh_mask_path}")
    return data_dir, mesh_mask_path


@pytest.fixture
def setup_perceiver_model(var_id_map):
    """Instantiates a lightweight multi-task PerceiverDiffusion model for CPU testing."""
    model = PerceiverDiffusion(
        num_variable_types=len(var_id_map),
        embedding_dim=64,
        num_latents=32,
        latent_dim=128,
        depth=2,
        in_channels=32
    )
    return model


# =============================================================================
# 1. CTX.PY TEST: METRIC TENSOR INTEGRATION
# =============================================================================

def test_grid_context_mesh_mask_metrics(real_dataset_paths):
    """Tests ctx.py loading of metric tensors (e1t, e2t, e3t, tmask) directly from NEMO mesh_mask.nc."""
    _, mesh_path = real_dataset_paths
    grid_ctx = GridContext.from_mesh_mask(mesh_path)

    assert hasattr(grid_ctx, "e1t"), "GridContext missing zonal scale factor e1t!"
    assert hasattr(grid_ctx, "e2t"), "GridContext missing meridional scale factor e2t!"
    assert hasattr(grid_ctx, "e3t"), "GridContext missing vertical layer thickness e3t!"
    assert hasattr(grid_ctx, "tmask"), "GridContext missing ocean/land mask tmask!"
    
    print(f"\n[TEST_LOG - ctx.py] Successfully loaded metric tensors & printed metrics:")
    print(f" -> e1t shape: {grid_ctx.e1t.shape} | mean: {grid_ctx.e1t.mean():.2f}m | min: {grid_ctx.e1t.min():.2f}m | max: {grid_ctx.e1t.max():.2f}m")
    print(f" -> e2t shape: {grid_ctx.e2t.shape} | mean: {grid_ctx.e2t.mean():.2f}m | min: {grid_ctx.e2t.min():.2f}m | max: {grid_ctx.e2t.max():.2f}m")
    print(f" -> e3t shape: {grid_ctx.e3t.shape} | vertical depth levels: {grid_ctx.e3t.shape[0]} | mean thickness: {grid_ctx.e3t.mean():.2f}m")
    print(f" -> Wet ocean cells (tmask sum): {grid_ctx.tmask.sum()} / Total cells: {grid_ctx.tmask.numel()}")


# =============================================================================
# 2. CONFIG OVERRIDE & AUXILIARY DIMENSION TEST (NEW)
# =============================================================================

def test_config_aux_channel_overrides():
    """Verifies that config parameters for auxiliary target channel and name can be cleanly customized."""
    config = GridInvariantTrainingConfig()
    
    assert hasattr(config, "aux_target_channel"), "Config missing aux_target_channel field!"
    assert hasattr(config, "aux_target_name"), "Config missing aux_target_name field!"
    assert config.aux_target_channel == 2
    assert config.aux_target_name == "n2"

    config.aux_target_channel = 3
    config.aux_target_name = "custom_strat_metric"

    print(f"\n[TEST_LOG - base_config.py] Config auxiliary overrides verified:")
    print(f" -> Overridden aux_target_channel: {config.aux_target_channel}")
    print(f" -> Overridden aux_target_name: {config.aux_target_name}")

    assert config.aux_target_channel == 3
    assert config.aux_target_name == "custom_strat_metric"


# =============================================================================
# 3. FEATURES.PY TEST: 32-CHANNEL TENSOR, DENSITY, AND N^2 CALCULATION
# =============================================================================

def test_feature_engineering_pipeline_and_n2(real_dataset_paths, base_config):
    """
    Tests features.py computation of density, 6-point spatial stencils, and N^2 frequency.
    Explicitly prints calculated metrics, N^2 values, and channel statistics from the snapshot.
    """
    data_dir, mesh_path = real_dataset_paths
    grid_ctx = GridContext.from_mesh_mask(mesh_path)

    toce_files = sorted(list(Path(data_dir).glob("*.toce.npy")))
    soce_files = sorted(list(Path(data_dir).glob("*.soce.npy")))

    assert len(toce_files) > 0 and len(soce_files) > 0, "No .toce.npy or .soce.npy files found in dataset directory!"

    toce = torch.tensor(np.load(toce_files[0]), dtype=torch.float32)
    soce = torch.tensor(np.load(soce_files[0]), dtype=torch.float32)

    feature_tensor_32 = construct_ocean_feature_tensor(toce, soce, grid_ctx)

    assert feature_tensor_32.shape == (32, *toce.shape), \
        f"Expected feature tensor shape (32, {toce.shape}), got {feature_tensor_32.shape}"

    n2_idx = base_config.aux_target_channel
    n2_slice = feature_tensor_32[n2_idx]
    valid_n2 = n2_slice[~torch.isnan(n2_slice)]

    print(f"\n[TEST_LOG - features.py] 32-Channel Feature Tensor Construction Complete.")
    print(f" -> Output Tensor Shape: {feature_tensor_32.shape}")
    print(f" -> Evaluated Auxiliary Target Channel ({base_config.aux_target_name} at index {n2_idx}) Statistics:")
    print(f"    - Min Value: {valid_n2.min().item():.6e}")
    print(f"    - Max Value: {valid_n2.max().item():.6e}")
    print(f"    - Mean Value: {valid_n2.mean().item():.6e}")
    print(f"    - Std Deviation: {valid_n2.std().item():.6e}")
    print(f" -> 6-Point Spatial Stencils & gradients evaluated successfully across all grid depths.")

    assert not torch.isnan(feature_tensor_32).all(), "Constructed feature tensor contains all NaNs!"


# =============================================================================
# 4. DATASET.PY TEST: GRID INVARIANT TOKEN DATASET
# =============================================================================

def test_grid_invariant_dataset_32_channel_integration(real_dataset_paths, var_id_map):
    """Tests dataset.py joint loading, 32-channel feature extraction, and token batch generation."""
    data_dir, mesh_path = real_dataset_paths
    grid_ctx = GridContext.from_mesh_mask(mesh_path)

    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=1,
        subsample_tokens=256,
        fields=None
    )

    assert len(dataset) > 0, "Dataset returned zero samples!"
    
    sample_vals, coords_4d, var_ids = dataset[0]
    
    print(f"\n[TEST_LOG - dataset.py] Token Dataset Item Loaded Successfully & Metric Shapes Printed:")
    print(f" -> Sample Feature Values shape: {sample_vals.shape} (Expected: [N_tokens, 32])")
    print(f" -> 4D Coordinates shape: {coords_4d.shape} (Expected: [N_tokens, 4])")
    print(f" -> Variable IDs shape: {var_ids.shape} (Expected: [N_tokens])")
    print(f" -> Feature Channel Min/Max Range: [{sample_vals.min():.4f}, {sample_vals.max():.4f}]")

    assert sample_vals.shape[-1] == 32, f"Expected 32 feature channels, got {sample_vals.shape[-1]}"
    assert coords_4d.shape[-1] == 4, f"Expected 4 spatial coordinates, got {coords_4d.shape[-1]}"


# =============================================================================
# 5. PERCEIVER_DIFFUSION.PY TEST: MULTI-TASK ARCHITECTURE
# =============================================================================

@pytest.mark.parametrize("batch_size, n_tokens", [
    (1, 128),
    (2, 256),
])
def test_perceiver_diffusion_multitask_shapes(setup_perceiver_model, batch_size, n_tokens):
    """Verifies multi-task PerceiverDiffusion outputs both 32-channel noise and stratification predictions."""
    model = setup_perceiver_model
    model.eval()

    noisy_vals = torch.randn(batch_size, n_tokens, 32)
    coords_4d = torch.randn(batch_size, n_tokens, 4)
    var_ids = torch.randint(0, 2, (batch_size, n_tokens))
    timesteps = torch.randint(0, 1000, (batch_size,))

    with torch.no_grad():
        pred_noise, pred_n2 = model(
            noisy_values=noisy_vals,
            coords_4d=coords_4d,
            var_ids=var_ids,
            timesteps=timesteps
        )

    assert pred_noise.shape == (batch_size, n_tokens, 32), f"Noise shape mismatch: {pred_noise.shape}"
    assert pred_n2.shape == (batch_size, n_tokens, 1), f"N^2 shape mismatch: {pred_n2.shape}"
    
    print(f"\n[TEST_LOG - perceiver_diffusion.py] Multi-task output metrics & shapes verified:")
    print(f" -> Batch Size: {batch_size} | Tokens: {n_tokens}")
    print(f" -> Output Noise Shape: {pred_noise.shape} | Mean Val: {pred_noise.mean().item():.4f}")
    print(f" -> Output Stratification Shape: {pred_n2.shape} | Mean Val: {pred_n2.mean().item():.4f}")


# =============================================================================
# 6. LOSS.PY TEST: HOMOSCEDASTIC UNCERTAINTY WEIGHTING
# =============================================================================

def test_dynamic_masked_loss_homoscedastic_weighting():
    """Verifies DynamicMaskedLoss homoscedastic uncertainty parameter optimization and gradient flow."""
    loss_fn = DynamicMaskedLoss(d0_norm=0.1175587)

    pred_noise = torch.randn(1, 64, 32, requires_grad=True)
    target_noise = torch.randn(1, 64, 32)
    pred_n2 = torch.randn(1, 64, 1, requires_grad=True)
    target_n2 = torch.randn(1, 64, 1)
    coords = torch.rand(1, 64, 4)

    loss = loss_fn(pred_noise, target_noise, pred_n2, target_n2, coords)
    loss.backward()

    assert not torch.isnan(loss), "Multi-task loss returned NaN!"
    assert loss.item() > 0.0, "Loss must be positive!"
    assert loss_fn.log_var_diff.grad is not None, "Homoscedastic log_var_diff missing gradient!"
    assert loss_fn.log_var_n2.grad is not None, "Homoscedastic log_var_n2 missing gradient!"
    
    sig_diff = torch.exp(loss_fn.log_var_diff).item() ** 0.5
    sig_n2 = torch.exp(loss_fn.log_var_n2).item() ** 0.5
    
    print(f"\n[TEST_LOG - loss.py] Homoscedastic uncertainty metrics verified & printed:")
    print(f" -> Combined Loss Value: {loss.item():.6f}")
    print(f" -> Learned sigma_diff: {sig_diff:.4f} (grad: {loss_fn.log_var_diff.grad.item():.4e})")
    print(f" -> Learned sigma_n2: {sig_n2:.4f} (grad: {loss_fn.log_var_n2.grad.item():.4e})")


# =============================================================================
# 7. EVALUATION PIPELINE TEST WITH NAN DIAGNOSTICS (UPDATED)
# =============================================================================

def test_evaluation_loop_pipeline(setup_perceiver_model, var_id_map, real_dataset_paths, base_config):
    """Tests the evaluation and active convection metrics extraction protocol on CPU with step-by-step NaN tracing."""
    data_dir, mesh_path = real_dataset_paths
    device = torch.device("cpu")
    model = setup_perceiver_model.to(device)
    model.eval()

    grid_ctx = GridContext.from_mesh_mask(mesh_path)
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir, grid_ctx=grid_ctx, var_id_map=var_id_map,
        num_samples=1, subsample_tokens=64, fields=None
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1)

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    loss_fn = DynamicMaskedLoss().to(device)
    n2_idx = base_config.aux_target_channel

    total_val_loss = 0.0
    with torch.no_grad():
        for batch_idx, (val_clean_vals, val_coords_4d, val_ids) in enumerate(dataloader):
            # --- DIAGNOSTIC STEP 1: Inspect dataset outputs ---
            print(f"\n[DIAGNOSTIC - Eval Batch {batch_idx}]")
            print(f" -> val_clean_vals NaN count: {torch.isnan(val_clean_vals).sum().item()} / {val_clean_vals.numel()}")
            print(f" -> val_coords_4d NaN count: {torch.isnan(val_coords_4d).sum().item()} / {val_coords_4d.numel()}")
            print(f" -> val_ids NaN count: {torch.isnan(val_ids.float()).sum().item()} / {val_ids.numel()}")

            val_noise = torch.randn_like(val_clean_vals)
            val_timesteps = torch.randint(0, 1000, (1,)).long()
            val_noisy = noise_scheduler.add_noise(val_clean_vals, val_noise, val_timesteps)
            val_target_n2 = val_clean_vals[..., n2_idx : n2_idx + 1]

            print(f" -> val_noisy NaN count: {torch.isnan(val_noisy).sum().item()}")
            print(f" -> val_target_n2 NaN count: {torch.isnan(val_target_n2).sum().item()}")

            val_pred_noise, val_pred_n2 = model(val_noisy, val_coords_4d, val_ids, val_timesteps)
            
            # --- DIAGNOSTIC STEP 2: Inspect model outputs ---
            print(f" -> val_pred_noise NaN count: {torch.isnan(val_pred_noise).sum().item()}")
            print(f" -> val_pred_n2 NaN count: {torch.isnan(val_pred_n2).sum().item()}")

            v_loss = loss_fn(val_pred_noise, val_noise, val_pred_n2, val_target_n2, val_coords_4d)
            print(f" -> Computed v_loss value: {v_loss.item()}")

            total_val_loss += v_loss.item()

    print(f"\n[TEST_LOG - evaluation pipeline] Evaluation pass complete. Total Loss: {total_val_loss:.6f}")
    assert not np.isnan(total_val_loss), "[DIAGNOSTIC ERROR] Evaluation loss evaluated to NaN!"
    assert total_val_loss > 0.0, "Evaluation loss should be positive!"


# =============================================================================
# 8. END-TO-END PIPELINE INTEGRATION TEST WITH NAN DIAGNOSTICS (UPDATED)
# =============================================================================

def test_end_to_end_pipeline_training_step(setup_perceiver_model, var_id_map, real_dataset_paths, base_config):
    """
    Executes a complete end-to-end CPU training step on actual data with detailed tensor-by-tensor NaN tracing.
    """
    data_dir, mesh_path = real_dataset_paths
    device = torch.device("cpu")
    
    model = setup_perceiver_model.to(device)
    model.train()

    grid_ctx = GridContext.from_mesh_mask(mesh_path)
    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,
        var_id_map=var_id_map,
        num_samples=1,
        subsample_tokens=128,
        fields=None
    )

    assert len(dataset) > 0, "Dataset returned zero samples!"
    sample_vals, coords_4d, var_ids = dataset[0]

    # --- DIAGNOSTIC STEP 1: Inspect raw sample components ---
    print(f"\n[DIAGNOSTIC - End-to-End Sample]")
    print(f" -> sample_vals NaN count: {torch.isnan(sample_vals).sum().item()} / {sample_vals.numel()}")
    print(f" -> coords_4d NaN count: {torch.isnan(coords_4d).sum().item()} / {coords_4d.numel()}")
    print(f" -> var_ids NaN count: {torch.isnan(var_ids.float()).sum().item()} / {var_ids.numel()}")

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    loss_fn = DynamicMaskedLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Batch Tensors
    clean_vals = sample_vals.unsqueeze(0).to(device)   # [1, N_tokens, 32]
    batch_coords = coords_4d.unsqueeze(0).to(device)   # [1, N_tokens, 4]
    batch_var_ids = var_ids.unsqueeze(0).to(device)    # [1, N_tokens]

    noise = torch.randn_like(clean_vals)
    timesteps = torch.randint(0, 1000, (1,), device=device).long()
    noisy_vals = noise_scheduler.add_noise(clean_vals, noise, timesteps)
    
    n2_idx = base_config.aux_target_channel
    target_n2 = clean_vals[..., n2_idx : n2_idx + 1]  

    print(f" -> noisy_vals NaN count: {torch.isnan(noisy_vals).sum().item()}")
    print(f" -> target_n2 NaN count: {torch.isnan(target_n2).sum().item()}")

    optimizer.zero_grad()
    pred_noise, pred_n2 = model(
        noisy_values=noisy_vals,
        coords_4d=batch_coords,
        var_ids=batch_var_ids,
        timesteps=timesteps
    )

    # --- DIAGNOSTIC STEP 2: Check model outputs before loss computation ---
    print(f" -> pred_noise NaN count: {torch.isnan(pred_noise).sum().item()}")
    print(f" -> pred_n2 NaN count: {torch.isnan(pred_n2).sum().item()}")

    loss = loss_fn(pred_noise, noise, pred_n2, target_n2, coords=batch_coords)
    
    # --- DIAGNOSTIC STEP 3: Check Homoscedastic Parameters ---
    print(f" -> Loss value: {loss.item()}")
    print(f" -> log_var_diff value: {loss_fn.log_var_diff.item()} | grad: {loss_fn.log_var_diff.grad}")
    print(f" -> log_var_n2 value: {loss_fn.log_var_n2.item()} | grad: {loss_fn.log_var_n2.grad}")

    loss.backward()
    optimizer.step()

    print(f"\n[TEST_LOG - End-to-End] CPU training step diagnostics captured.")
    assert not torch.isnan(loss), "End-to-end training loss returned NaN!"
    assert loss.item() > 0.0, "End-to-end training loss should be positive!"