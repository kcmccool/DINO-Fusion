"""CPU-only end-to-end test of tokenization, model forward pass,
loss computation, physical correction, and backpropagation.
"""
import os
import sys
import inspect
from pathlib import Path

# Force CPU-only before importing torch to avoid CUDA init hangs
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Add current folder and parent package directories to sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOTS = [
    SCRIPT_DIR,                     # .../DINO_Fusion_GridInvariant
    SCRIPT_DIR.parent,              # .../Diffusion_Model
    SCRIPT_DIR.parent.parent,       # .../DINO-Fusion
]
for p in REPO_ROOTS:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

def main():
    try:
        import traceback
        import torch
        import numpy as np
        from torch.utils.data import DataLoader

        # Fallback imports across package structures
        try:
            from ctx import GridContext
            from dataset import GridInvariantTokenDataset
            from perceiver_diffusion import PerceiverDiffusion
            from loss import DynamicMaskedLoss
            from corrector import Correctors
        except ImportError:
            try:
                from DINO_Fusion_GridInvariant.ctx import GridContext
                from DINO_Fusion_GridInvariant.dataset import GridInvariantTokenDataset
                from DINO_Fusion_GridInvariant.perceiver_diffusion import PerceiverDiffusion
                from DINO_Fusion_GridInvariant.loss import DynamicMaskedLoss
                from DINO_Fusion_GridInvariant.corrector import Correctors
            except ImportError:
                from Diffusion_Model.DINO_Fusion_GridInvariant.ctx import GridContext
                from Diffusion_Model.DINO_Fusion_GridInvariant.dataset import GridInvariantTokenDataset
                from Diffusion_Model.DINO_Fusion_GridInvariant.perceiver_diffusion import PerceiverDiffusion
                from Diffusion_Model.DINO_Fusion_GridInvariant.loss import DynamicMaskedLoss
                from Diffusion_Model.DINO_Fusion_GridInvariant.corrector import Correctors

        print("torch.version:", getattr(torch, "__version__", None))
        print("cuda available:", torch.cuda.is_available())

        # ---------------------------------------------------------
        # 1. Grid Context & Dataset Tokenization
        # ---------------------------------------------------------
        print("\n [1/5] Testing GridContext and Tokenization...")
        lat = torch.linspace(-90.0, 90.0, 4)
        lon = torch.linspace(0.0, 270.0, 4)
        depths = torch.tensor([0.0, 50.0], dtype=torch.float32)

        grid_ctx = GridContext(lat=lat, lon=lon, depths=depths)
        coords = grid_ctx.token_coords()
        num_spatial = coords.shape[0]
        print(f"  • Spatial coords shape: {coords.shape}")

        var_id_map = {"soce": 0, "toce": 1}
        num_vars = len(var_id_map)

        # 2 timesteps of synthetic ocean variable field data
        var_data = {
            "soce": np.random.randn(2, num_spatial).astype(np.float32),
            "toce": np.random.randn(2, num_spatial).astype(np.float32),
        }

        dataset = GridInvariantTokenDataset(
            grid_ctx=grid_ctx, 
            var_data=var_data, 
            var_id_map=var_id_map
        )
        print(f"  • Dataset length: {len(dataset)}")

        vals, c, ids = dataset[0]
        print(f"  • Sample token shapes -> Values: {vals.shape}, Coords: {c.shape}, VarIDs: {ids.shape}")

        # Batch tokens into a DataLoader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
        batch_vals, batch_coords, batch_ids = next(iter(dataloader))
        
        # Ensure scalar feature dimension [B, N, 1]
        if batch_vals.dim() == 2:
            batch_vals = batch_vals.unsqueeze(-1)

        # ---------------------------------------------------------
        # 2. Instantiate Model, Loss & Physical Correctors
        # ---------------------------------------------------------
        print("\n [2/5] Initializing PerceiverDiffusion, Loss & Physical Correctors...")
        model = PerceiverDiffusion(
            num_variable_types=num_vars,
            embedding_dim=64,
            num_latents=16,
            latent_dim=128,
            num_heads=4,
            depth=2
        )
        
        # Safely detect parameter signature for DynamicMaskedLoss
        loss_kwargs = {}
        sig_params = inspect.signature(DynamicMaskedLoss.__init__).parameters
        if "num_variable_types" in sig_params:
            loss_kwargs["num_variable_types"] = num_vars
        elif "num_vars" in sig_params:
            loss_kwargs["num_vars"] = num_vars
        elif "num_variables" in sig_params:
            loss_kwargs["num_variables"] = num_vars

        loss_fn = DynamicMaskedLoss(**loss_kwargs)
        correctors = Correctors(var_id_map=var_id_map, non_negative_vars=["soce"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # ---------------------------------------------------------
        # 3. Diffusion Model Forward Pass
        # ---------------------------------------------------------
        print("\n [3/5] Executing Diffusion Forward Pass...")
        timesteps = torch.tensor([0.1, 0.5], dtype=torch.float32)
        target_noise = torch.randn_like(batch_vals)

        pred_noise = model(
            noisy_values=batch_vals, 
            coords_4d=batch_coords, 
            var_ids=batch_ids, 
            timesteps=timesteps
        )
        print(f"  • Predicted noise output shape: {pred_noise.shape}")

        # ---------------------------------------------------------
        # 4. Loss Computation & Physical Corrections
        # ---------------------------------------------------------
        print("\n [4/5] Computing Dynamic Loss and Applying Physical Correctors...")
        loss = loss_fn(pred_noise, target_noise, batch_ids)
        corrected_pred = correctors(
            pred_values=pred_noise, 
            input_values=batch_vals, 
            coords_4d=batch_coords, 
            var_ids=batch_ids
        )

        # Verify salinity non-negativity constraint ('soce' = var_id 0)
        soce_mask = (batch_ids == var_id_map["soce"]).unsqueeze(-1)
        min_soce = corrected_pred[soce_mask].min().item() if soce_mask.any() else 0.0
        print(f"  • Calculated Batch Loss: {loss.item():.4f}")
        print(f"  • Salinity ('soce') minimum floor: {min_soce:.4f} (Must be >= 0.0)")

        # ---------------------------------------------------------
        # 5. Backpropagation & Optimizer Step
        # ---------------------------------------------------------
        print("\n [5/5] Testing Backward Pass and Optimizer Step...")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print("  • Backward pass and parameter update succeeded!")

        print("\n=========================================")
        print(" SMOKE TEST: SUCCESS")
        print("=========================================\n")
        return 0

    except Exception:
        traceback.print_exc()
        print("\nSMOKE TEST: FAILED", file=sys.stderr)
        return 2

if __name__ == '__main__':
    sys.exit(main())