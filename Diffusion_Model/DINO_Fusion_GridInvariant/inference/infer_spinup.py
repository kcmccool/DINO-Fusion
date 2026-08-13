# SPDX-License-Identifier: Apache-2.0
import os
import torch
import numpy as np
from pathlib import Path
import yaml
import sys

# Ensure project root is in sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from DINO_Fusion_GridInvariant.dataset import GridInvariantTokenDataset
from DINO_Fusion_GridInvariant.perceiver_diffusion import PerceiverDiffusion
from DINO_Fusion_GridInvariant.ctx import GridContext
from DINO_Fusion_GridInvariant.base_config import GridInvariantTrainingConfig
from diffusers import DDPMScheduler


@torch.no_grad()
def run_spinup_generation_test(
    config: GridInvariantTrainingConfig, 
    ckpt_path: str = None, 
    sample_idx: int = 0, 
    num_inference_steps: int = 50
):
    """
    Runs a multi-step diffusion reverse sampling loop starting from a 
    chaotic/un-spun-up snapshot (or test sample) to project it to equilibrium.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[SpinUp Test] Initializing on device: {device}")

    # 1. Initialize GridContext & Dataset Slices
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)
    full_depths = grid_ctx.depths.cpu().numpy()

    fields_slices = {}
    if hasattr(config, "fields") and config.fields:
        for var_name, bounds in config.fields.items():
            if isinstance(bounds, list):
                fields_slices[var_name] = slice(*bounds)
            elif isinstance(bounds, slice):
                fields_slices[var_name] = bounds

    dataset = GridInvariantTokenDataset(
        data_dir=os.path.dirname(config.data_file),
        grid_ctx=grid_ctx,
        var_id_map=config.var_id_map,
        num_samples=1800,
        subsample_tokens=None,
        fields=fields_slices if fields_slices else None
    )

    # 2. Initialize Model Architecture
    model = PerceiverDiffusion(
        num_variable_types=len(config.var_id_map),
        embedding_dim=config.arch.embedding_dim,
        num_latents=config.arch.num_latents,
        latent_dim=config.arch.latent_dim,
        num_heads=config.arch.num_heads,
        depth=config.arch.depth
    ).to(device)

    # 3. Locate and Load Checkpoint
    if ckpt_path is None:
        ckpt_files = sorted(Path(config.output_dir).glob("dino_fusion_epoch_*.pt"))
        if not ckpt_files:
            raise FileNotFoundError(f"No checkpoint files found in {config.output_dir}")
        ckpt_path = str(ckpt_files[-1])

    print(f"Loading checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 4. Initialize DDPM Scheduler for Multi-Step Sampling
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config.num_train_timesteps,
        beta_schedule="linear"
    )
    noise_scheduler.set_timesteps(num_inference_steps)

    # 5. Grab a sample (Here using a dataset snapshot as a proxy for your chaotic input state)
    print(f"Pulling test sample at index {sample_idx}...")
    sample_vals, coords_4d, var_ids = dataset[sample_idx]
    
    # Add batch dimension and move to device
    xt = sample_vals.unsqueeze(0).to(device)
    coords_4d_batched = coords_4d.unsqueeze(0).to(device)
    var_ids_batched = var_ids.unsqueeze(0).to(device)

    # Optional: If you want to simulate an explicitly chaotic state, you can inject 
    # extra random noise or partial corruption here:
    # xt = noise_scheduler.add_noise(xt, torch.randn_like(xt), torch.tensor([300], device=device))

    print(f"Running multi-step reverse diffusion sampling ({num_inference_steps} steps)...")
    
    # 6. Multi-step Reverse Sampling Loop
    for t in noise_scheduler.timesteps:
        timestep_tensor = torch.full((xt.shape[0],), t.item(), device=device, dtype=torch.long)
        
        # Predict noise using PerceiverDiffusion
        pred_noise = model(
            noisy_values=xt,
            coords_4d=coords_4d_batched,
            var_ids=var_ids_batched,
            timesteps=timestep_tensor
        )
        
        # Step backward through the scheduler to project closer to equilibrium
        xt = noise_scheduler.step(pred_noise, t, xt).prev_sample

    print("Sampling complete! Reconstructing tokens back into spatial grids...")

    # 7. Reconstruct final tokens back to structured grids
    reconstructed_grids = dataset.reconstruct_tokens_to_grids(
        tokens=xt.squeeze(0),
        var_ids=var_ids,
        batch_idx=0,
        denormalize=True
    )

    print("[SpinUp Test] Successfully generated equilibrium-projected grids!")
    return reconstructed_grids


if __name__ == "__main__":
    # Config loading block consistent with evaluate.py and train.py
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

    run_spinup_generation_test(config, num_inference_steps=50)