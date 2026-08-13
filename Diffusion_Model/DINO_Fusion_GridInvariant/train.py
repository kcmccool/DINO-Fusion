# SPDX-License-Identifier: Apache-2.0
import os
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from diffusers import DDPMScheduler
from pathlib import Path
import yaml
import sys
import time

sys.path.append(str(Path(__file__).resolve().parent.parent))

from DINO_Fusion_GridInvariant.dataset import GridInvariantTokenDataset
from DINO_Fusion_GridInvariant.perceiver_diffusion import PerceiverDiffusion
from DINO_Fusion_GridInvariant.loss import DynamicMaskedLoss
from DINO_Fusion_GridInvariant.ctx import GridContext
from DINO_Fusion_GridInvariant.base_config import GridInvariantTrainingConfig

# --- GPU ACCELERATION FLAGS ---
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def log_gpu_resource_usage(prefix: str = ""):
    """Logs allocated, reserved, and peak GPU VRAM usage."""
    if torch.cuda.is_available():
        allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        max_allocated_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(
            f"[{prefix}] VRAM Allocated: {allocated_gb:.2f} GB | "
            f"Reserved: {reserved_gb:.2f} GB | Peak: {max_allocated_gb:.2f} GB",
            flush=True
        )


class EarlyStopping:
    """Monitors epoch validation loss and signals when training should halt."""
    def __init__(self, patience: int = 20, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def run_evaluation(model, eval_dataloader, loss_fn, noise_scheduler, device):
    """Executes a full evaluation pass over the temporal validation set."""
    model.eval()
    loss_fn.eval()
    total_val_loss = 0.0

    with torch.no_grad():
        for val_clean_vals, val_coords_4d, val_ids in eval_dataloader:
            val_clean_vals = val_clean_vals.to(device, non_blocking=True)
            val_coords_4d = val_coords_4d.to(device, non_blocking=True)
            val_ids = val_ids.to(device, non_blocking=True)

            B_v, N_v, _ = val_clean_vals.shape
            val_noise = torch.randn_like(val_clean_vals, device=device)
            val_timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (B_v,), device=device
            ).long()

            val_noisy_vals = noise_scheduler.add_noise(val_clean_vals, val_noise, val_timesteps)

            with torch.amp.autocast('cuda' if device.type == 'cuda' else 'cpu', dtype=torch.bfloat16):
                val_pred_noise = model(
                    noisy_values=val_noisy_vals,
                    coords_4d=val_coords_4d,
                    var_ids=val_ids,
                    timesteps=val_timesteps
                )
                val_loss = loss_fn(val_pred_noise, val_noise, val_coords_4d)

            total_val_loss += val_loss.item()

    return total_val_loss / max(1, len(eval_dataloader))


def train_dino_fusion(config: GridInvariantTrainingConfig):
    os.makedirs(config.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Device Initialized: {gpu_name} ({total_vram_gb:.2f} GB Total VRAM)", flush=True)
        torch.cuda.reset_peak_memory_stats()

    print(f"Initializing GridContext from {config.mesh_mask_path}...", flush=True)
    grid_ctx = GridContext.from_mesh_mask(config.mesh_mask_path)

    fields_slices = {}
    if hasattr(config, "fields") and config.fields:
        for var_name, bounds in config.fields.items():
            if isinstance(bounds, list):
                fields_slices[var_name] = slice(*bounds)
            elif isinstance(bounds, slice):
                fields_slices[var_name] = bounds

    print("Initializing dataset from disk with structured slicing...", flush=True)
    full_dataset = GridInvariantTokenDataset(
        data_dir=os.path.dirname(config.data_file),
        grid_ctx=grid_ctx,
        var_id_map=config.var_id_map,
        num_samples=1800,
        subsample_tokens=config.subsample_tokens,
        fields=fields_slices if fields_slices else None
    )

    total_samples = len(full_dataset)
    val_ratio = 0.15
    val_size = int(total_samples * val_ratio)
    train_size = total_samples - val_size

    train_indices = list(range(0, train_size))
    val_indices = list(range(train_size, total_samples))

    train_dataset = Subset(full_dataset, train_indices)
    sample_vals, sample_coords, sample_ids = train_dataset[0]
    print(f"===> [CHECK] Snapshot sequence length (N): {sample_vals.shape[0]} tokens", flush=True)
    eval_dataset = Subset(full_dataset, val_indices)

    print(f"Contiguous temporal split created: {len(train_dataset)} training snapshots (0->{train_size-1}) | "
          f"{len(eval_dataset)} validation snapshots ({train_size}->{total_samples-1}).", flush=True)

    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=config.train_batch_size, 
        shuffle=True, 
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=seed_worker
    )

    eval_dataloader = DataLoader(
        eval_dataset, 
        batch_size=config.eval_batch_size, 
        shuffle=False, 
        drop_last=False,
        num_workers=2,
        persistent_workers=True,
        pin_memory=True,
    )

    print("Instantiating PerceiverDiffusion model...", flush=True)
    model = PerceiverDiffusion(
        num_variable_types=len(config.var_id_map),
        embedding_dim=config.arch.embedding_dim,
        num_latents=config.arch.num_latents,
        latent_dim=config.arch.latent_dim,
        num_heads=config.arch.num_heads,
        depth=config.arch.depth
    ).to(device)

    log_gpu_resource_usage("Model Load")

    try:
        model = torch.compile(model, mode="default")
        print(" PyTorch model compilation enabled (mode='default')", flush=True)
    except Exception as e:
        print(f" Warning: Could not compile model ({e}). Continuing in eager mode.", flush=True)

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config.num_train_timesteps,
        beta_schedule="linear"
    )

    D0_START_NORM = 0.1175587
    D0_END_NORM = 0.470235
    W_FLOOR = 0.10

    loss_fn = DynamicMaskedLoss(d0_norm=D0_START_NORM, w_floor=W_FLOOR).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.learning_rate, 
        weight_decay=1e-2
    )

    # Allow full run duration from config
    target_epochs = config.num_epochs
    
    # Cosine annealing learning rate scheduler down to 1e-6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=target_epochs, eta_min=1e-6
    )

    # Epoch-level early stopping with 15 epochs of patience
    #early_stopping = EarlyStopping(patience=15, min_delta=1e-4)

    print(f"Starting training on {device} for up to {target_epochs} epochs...", flush=True)

    overall_start_time = time.time()
    global_step = 0
    VAL_STEP_INTERVAL = 255
    best_val_loss = float("inf")

    for epoch in range(1, target_epochs + 1):
        epoch_start_time = time.time()

        if target_epochs > 1:
            progress = (epoch - 1) / (target_epochs - 1)
        else:
            progress = 1.0
        current_d0_norm = D0_START_NORM + progress * (D0_END_NORM - D0_START_NORM)
        loss_fn.set_d0_norm(current_d0_norm)

        model.train()
        loss_fn.train()
        total_epoch_loss = 0.0

        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n[Epoch {epoch}/{target_epochs}] Starting execution (LR: {current_lr:.2e})...", flush=True)
        
        for step, (clean_vals, coords_4d, var_ids) in enumerate(train_dataloader):
            global_step += 1
            step_start = time.time()

            clean_vals = clean_vals.to(device, non_blocking=True)
            coords_4d = coords_4d.to(device, non_blocking=True)
            var_ids = var_ids.to(device, non_blocking=True)

            B, N, _ = clean_vals.shape
            noise = torch.randn_like(clean_vals, device=device)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (B,), device=device).long()
            noisy_vals = noise_scheduler.add_noise(clean_vals, noise, timesteps)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda' if device.type == 'cuda' else 'cpu', dtype=torch.bfloat16):
                pred_noise = model(
                    noisy_values=noisy_vals,
                    coords_4d=coords_4d,
                    var_ids=var_ids,
                    timesteps=timesteps
                )
                loss = loss_fn(pred_noise, noise, coords_4d)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            step_time = time.time() - step_start
            total_epoch_loss += loss.item()

            if step % 10 == 0:
                print(
                    f"[Epoch {epoch} | Step {step:4d}/{len(train_dataloader)}] "
                    f"Loss = {loss.item():.6f} ({step_time:.2f}s/step)",
                    flush=True
                )
                log_gpu_resource_usage(f"Step {step}")

            # --- MID-EPOCH SAFETY LOGGING (NO EARLY STOPPING TRIGGER HERE) ---
            if global_step % VAL_STEP_INTERVAL == 0:
                print(f"\n>>> Mid-Epoch Validation Checkpoint at Global Step {global_step}...", flush=True)
                mid_val_loss = run_evaluation(model, eval_dataloader, loss_fn, noise_scheduler, device)
                print(f">>> Mid-Epoch Val Loss: {mid_val_loss:.6f}", flush=True)

                ckpt_path = os.path.join(config.output_dir, f"dino_fusion_step_{global_step}.pt")
                torch.save({
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": mid_val_loss,
                    "d0_norm": current_d0_norm,
                }, ckpt_path)
                print(f" Saved safety step checkpoint to {ckpt_path}", flush=True)

                model.train()
                loss_fn.train()

        avg_train_loss = total_epoch_loss / len(train_dataloader)

        # --- END OF EPOCH EVALUATION & SCHEDULER STEP ---
        print(f"\nRunning End-of-Epoch Validation for Epoch {epoch}...", flush=True)
        avg_val_loss = run_evaluation(model, eval_dataloader, loss_fn, noise_scheduler, device)
        epoch_duration = time.time() - epoch_start_time

        # Update learning rate schedule
        scheduler.step()

        print(
            f"Epoch [{epoch}/{target_epochs}] Complete | (d0_norm: {current_d0_norm:.4f}) - "
            f"Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f} - Time: {epoch_duration/3600:.2f} hours",
            flush=True
        )
        log_gpu_resource_usage(f"Epoch {epoch} End")

        # Save standard epoch checkpoint
        ckpt_path = os.path.join(config.output_dir, f"dino_fusion_epoch_{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "d0_norm": current_d0_norm,
        }, ckpt_path)
        print(f" Saved epoch checkpoint to {ckpt_path}", flush=True)

        # Save absolute best model checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_ckpt_path = os.path.join(config.output_dir, "dino_fusion_best.pt")
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "d0_norm": current_d0_norm,
            }, best_ckpt_path)
            print(f" *** New best validation loss achieved ({best_val_loss:.6f})! Saved to {best_ckpt_path} ***", flush=True)

        # Check Early Stopping strictly per epoch
        #if early_stopping(avg_val_loss):
        #    print(f"\n [EARLY STOPPING TRIGGERED] Val loss did not improve for {early_stopping.patience} full epochs. Halting training.", flush=True)
        #    break

    total_duration = time.time() - overall_start_time
    print(f"Training complete! Total execution time: {total_duration/3600:.2f} hours", flush=True)


if __name__ == "__main__":
    config = GridInvariantTrainingConfig()

    config_path = Path("config.yaml")
    if not config_path.exists():
        candidate = Path(__file__).parent / "config.yaml"
        if candidate.exists():
            config_path = candidate

    if config_path.exists():
        print(f"Loading configuration overrides from {config_path}...", flush=True)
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
    else:
        print("Warning: config.yaml not found. Using default base_config values.", flush=True)

    train_dino_fusion(config)