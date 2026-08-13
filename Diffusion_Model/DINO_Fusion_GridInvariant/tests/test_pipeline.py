# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn as nn
import numpy as np
from diffusers import DDPMScheduler

# Import custom repository modules
# Import custom repository modules
from DINO_Fusion_GridInvariant.augment_input import make_4d_coordinate_grid
from DINO_Fusion_GridInvariant.ctx import GridContext
from DINO_Fusion_GridInvariant.dataset import GridInvariantTokenDataset
from DINO_Fusion_GridInvariant.perceiver_diffusion import PerceiverDiffusion
from DINO_Fusion_GridInvariant.loss import DynamicMaskedLoss
from DINO_Fusion_GridInvariant.corrector import NonNegativeCorrector, OceanHeatCorrector, Correctors


@pytest.fixture
def var_id_map():
    return {"soce": 0, "toce": 1, "ssh": 2}


@pytest.fixture
def setup_perceiver_model(var_id_map):
    model = PerceiverDiffusion(
        num_variable_types=len(var_id_map),
        embedding_dim=64,   # Lightweight for quick test execution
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
    (2, 1024),
    (4, 4096),   # Heavy token load check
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
    
    noisy_vals = torch.randn(2, 512, 1, requires_grad=True)
    coords_4d = torch.randn(2, 512, 4)
    var_ids = torch.randint(0, 3, (2, 512))
    timesteps = torch.tensor([100, 500])

    pred_noise = model(noisy_vals, coords_4d, var_ids, timesteps)
    loss = torch.mean(pred_noise ** 2)
    
    optimizer.zero_grad()
    loss.backward()

    # Verify no dangling parameters without gradients
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter '{name}' did not receive any gradient!"
            assert not torch.isnan(param.grad).any(), f"NaN gradient found in parameter '{name}'!"


# =============================================================================
# GRID CONTEXT & DATASET TOKENIZATION TESTS
# =============================================================================

def test_grid_context_metadata():
    """Verifies GridContext correctly generates spatial token coordinates and masks."""
    lat = torch.linspace(-90.0, 90.0, 4)
    lon = torch.linspace(0.0, 270.0, 4)
    depths = torch.tensor([0.0, 50.0], dtype=torch.float32)
    label_mask = torch.ones((2, 4, 4), dtype=torch.bool)

    grid_ctx = GridContext(lat=lat, lon=lon, depths=depths, label_mask=label_mask)
    coords = grid_ctx.token_coords()
    mask = grid_ctx.token_mask()
    
    assert coords.shape == (2 * 4 * 4, 4), f"Expected coords shape {(2 * 4 * 4, 4)}, got {coords.shape}"
    assert mask.sum().item() == coords.shape[0], "Mask active count does not match total token coordinates!"


def test_grid_invariant_dataset_loading():
    """Verifies GridInvariantTokenDataset correctly loads actual data from disk, handles infos/ masks, and returns valid tensors."""
    import os
    
    data_dir = r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
    if not os.path.exists(data_dir):
        pytest.skip("Actual dataset directory not found; skipping disk-backed dataset test.")

    var_id_map = {"soce": 0, "toce": 1, "ssh": 2}
    
    # --- FIXED: Dynamically load grid dimensions from the actual dataset files ---
    # Inspect one of the mask files to deduce the true spatial shape
    sample_mask = np.load(os.path.join(data_dir, "infos", "mask.soce.npy"))
    # If 3D mask: (depth, lat, lon) or 2D: (lat, lon)
    if sample_mask.ndim == 3:
        D, H, W = sample_mask.shape
        depths = torch.linspace(0.0, 100.0, D)
    else:
        H, W = sample_mask.shape
        depths = torch.tensor([0.0], dtype=torch.float32)
        
    lat = torch.linspace(-90.0, 90.0, H)
    lon = torch.linspace(0.0, 360.0, W)
    label_mask = torch.tensor(sample_mask, dtype=torch.bool)
    
    grid_ctx = GridContext(lat=lat, lon=lon, depths=depths, label_mask=label_mask)
    # --------------------------------------------------------------------------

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
    
    assert not torch.isnan(sample_vals).any(), "NaN values detected in dataset sample output!"
    assert not torch.isnan(coords_4d).any(), "NaN values detected in coordinate grid!"

# =============================================================================
# 2. LOSS FUNCTION & DYNAMIC MASKING TESTS
# =============================================================================

def test_dynamic_masked_loss_running_var_update():
    """
    Verifies that running variance buffers update smoothly during training
    and remain static during evaluation mode.
    """
    loss_fn = DynamicMaskedLoss(num_channels=1, alpha=0.9)
    initial_var = loss_fn.running_variance.clone()

    pred = torch.randn(4, 256, 1)
    target = torch.randn(4, 256, 1) * 5.0  # High variance target

    # 1. Training mode update test
    loss_fn.train()
    _ = loss_fn(pred, target)
    updated_var = loss_fn.running_variance.clone()
    
    assert not torch.equal(initial_var, updated_var), "Running variance buffer failed to update during train step!"

    # 2. Eval mode invariance test
    loss_fn.eval()
    _ = loss_fn(pred, target)
    assert torch.equal(updated_var, loss_fn.running_variance), "Running variance changed during eval step!"


# =============================================================================
# 3. PHYSICAL CORRECTORS & BOUNDARY CONSTRAINTS
# =============================================================================

def test_non_negative_corrector(var_id_map):
    """
    Ensures salinity ('soce') non-negativity physical boundaries strictly floor negative predictions
    to 0.0 while leaving temperature and SSH untouched.
    """
    corrector = NonNegativeCorrector(non_negative_vars=["soce"], var_id_map=var_id_map)
    
    # [Batch=1, N_tokens=3, 1]
    # Token 0: Salinity (neg), Token 1: Temp (neg), Token 2: SSH (neg)
    pred_vals = torch.tensor([[[-5.0], [-10.0], [-2.0]]])
    input_vals = torch.zeros_like(pred_vals)
    coords_4d = torch.zeros((1, 3, 4))
    var_ids = torch.tensor([[0, 1, 2]])  # soce, toce, ssh

    corrected = corrector(pred_vals, input_vals, coords_4d, var_ids)

    # Salinity (idx 0) must be floored at 0.0
    assert corrected[0, 0, 0].item() == 0.0, "Salinity negative value was not floored to 0.0!"
    # Temperature (idx 1) can legally be negative (e.g., sub-zero seawater)
    assert corrected[0, 1, 0].item() == -10.0, "Temperature was incorrectly modified!"


def test_ocean_heat_corrector_conservation(var_id_map):
    """
    Tests exact Global Ocean Heat Content conservation: Ensures temperature token scaling
    matches expected integrated thermal energy delta across steps.
    """
    heat_corrector = OceanHeatCorrector(
        var_id_map=var_id_map, 
        temp_var_name="toce", 
        flux_var_name="hfds",
        seconds_per_step=86400.0
    )

    n_tokens = 100
    batch_size = 2

    # All tokens are temperature (id = 1)
    var_ids = torch.full((n_tokens,), var_id_map["toce"], dtype=torch.long)
    T_input = torch.full((batch_size, n_tokens, 1), 10.0)  # 10 °C
    T_pred = torch.full((batch_size, n_tokens, 1), 12.0)   # Uncorrected drift to 12 °C
    
    cell_vols = torch.ones(n_tokens, 1) * 1e6  # 1e6 m^3 per cell
    surface_areas = torch.ones(n_tokens, 1) * 1e4

    # Apply heat correction
    T_corrected = heat_corrector(
        pred_values=T_pred,
        input_values=T_input,
        coords_4d=torch.zeros(n_tokens, 4),
        var_ids=var_ids,
        cell_volumes=cell_vols,
        surface_areas=surface_areas,
        geothermal_flux=None  # Zero external flux scenario
    )

    # With zero surface/geothermal flux, target heat content equals input heat content (T_input = 10.0)
    assert torch.allclose(T_corrected, T_input, atol=1e-4), \
        f"Heat conservation failed! Expected rescaled temp ~10.0, got {T_corrected.mean().item()}"


# =============================================================================
# 4. GPU MEMORY LEAK & OVERFITTING BENCHMARK
# =============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stress test requires GPU")
def test_cuda_memory_leak_and_throughput(setup_perceiver_model):
    """
    Runs 20 consecutive training iterations on GPU with large token sub-clouds
    to detect hidden memory leaks or OOM issues prior to cluster execution.
    """
    device = torch.device("cuda")
    model = setup_perceiver_model.to(device)
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = DynamicMaskedLoss(num_channels=1).to(device)

    # Track GPU memory baseline
    torch.cuda.empty_cache()
    initial_memory = torch.cuda.memory_allocated(device)

    # Heavy token load simulation
    batch_size = 2
    n_tokens = 8192

    for _ in range(20):
        optimizer.zero_grad()
        
        noisy_vals = torch.randn(batch_size, n_tokens, 1, device=device)
        coords_4d = torch.randn(batch_size, n_tokens, 4, device=device)
        var_ids = torch.randint(0, 3, (batch_size, n_tokens), device=device)
        timesteps = torch.randint(0, 1000, (batch_size,), device=device)
        target_noise = torch.randn_like(noisy_vals)

        pred_noise = model(noisy_vals, coords_4d, var_ids, timesteps)
        loss = loss_fn(pred_noise, target_noise)
        
        loss.backward()
        optimizer.step()

    torch.cuda.empty_cache()
    final_memory = torch.cuda.memory_allocated(device)

    # Ensure CUDA memory consumption stays flat across iterations (max 10MB tolerance for cache/overhead)
    memory_drift_mb = (final_memory - initial_memory) / (1024 * 1024)
    assert memory_drift_mb < 10.0, f"Potential CUDA Memory Leak Detected! Drifted by {memory_drift_mb:.2f} MB"

# =============================================================================
# 5. REAL DATA END-TO-END INTEGRATION TEST
# =============================================================================

@pytest.mark.parametrize("data_dir", [
    r"C:\2025\MSc CS AI\Thesis\NEMO Spin-Up Benchmark\DINO-Fusion\dino_1_4_degree_coarse_240125"
])
def test_real_data_end_to_end_pipeline(setup_perceiver_model, var_id_map, data_dir):
    import os
    import numpy as np
    if not os.path.exists(data_dir):
        pytest.skip(f"Actual data directory not found at {data_dir}; skipping real data test.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = setup_perceiver_model.to(device)
    model.train()

    print(f"\n[E2E Real Data] Loading dataset from: {data_dir}")
    
    # --- FIXED: Dynamically load true spatial dimensions from actual dataset mask files ---
    infos_dir = os.path.join(data_dir, "infos")
    mask_files = [f for f in os.listdir(infos_dir) if f.startswith("mask.") and f.endswith(".npy")]
    if not mask_files:
        pytest.skip("No mask files found in the dataset infos directory.")
    
    sample_mask = np.load(os.path.join(infos_dir, mask_files[0]))
    
    if sample_mask.ndim == 3:
        D, H, W = sample_mask.shape
        depths = torch.linspace(0.0, 100.0, D)
    else:
        H, W = sample_mask.shape
        depths = torch.tensor([0.0], dtype=torch.float32)
        
    lat = torch.linspace(-90.0, 90.0, H)
    lon = torch.linspace(0.0, 360.0, W)
    label_mask = torch.tensor(sample_mask, dtype=torch.bool)
    
    grid_ctx = GridContext(lat=lat, lon=lon, depths=depths, label_mask=label_mask)
    # ----------------------------------------------------------------------------------

    dataset = GridInvariantTokenDataset(
        data_dir=data_dir,
        grid_ctx=grid_ctx,  
        var_id_map=var_id_map,
        num_samples=2,          
        subsample_tokens=256    
    )

    assert len(dataset) > 0, "Dataset loaded zero samples from path!"
    sample_vals, coords_4d, var_ids = dataset[0]

    assert sample_vals.ndim == 2, "Sample values must be 2D [N_tokens, 1]"
    assert coords_4d.ndim == 2 and coords_4d.shape[1] == 4, "Coordinates must be [N_tokens, 4]"

    # 2. Setup training components
    noise_scheduler = DDPMScheduler(num_train_timesteps=100)
    loss_fn = DynamicMaskedLoss(num_channels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 3. Batch formatting & Forward pass
    optimizer.zero_grad()
    clean_vals = sample_vals.unsqueeze(0).to(device)       # [Batch=1, N_tokens, 1]
    batch_coords = coords_4d.unsqueeze(0).to(device)       # [Batch=1, N_tokens, 4]
    batch_var_ids = var_ids.unsqueeze(0).to(device)        # [Batch=1, N_tokens]

    noise = torch.randn_like(clean_vals)
    timesteps = torch.randint(0, 100, (1,), device=device).long()
    noisy_vals = noise_scheduler.add_noise(clean_vals, noise, timesteps)

    pred_noise = model(
        noisy_values=noisy_vals,
        coords_4d=batch_coords,
        var_ids=batch_var_ids,
        timesteps=timesteps
    )

    loss = loss_fn(pred_noise, noise)
    
    # 4. Backward pass & Validation
    loss.backward()
    optimizer.step()

    assert not torch.isnan(loss), "Training loss returned NaN on real data!"
    print(f"[E2E Real Data] Success! Training step completed with real NEMO data. Loss: {loss.item():.4f}")