# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

# Import the single source of truth for the grid-invariant dataset loader
from .dataset import GridInvariantTokenDataset

# Maintain backward compatibility for scripts importing OceanTokenDataset directly
OceanTokenDataset = GridInvariantTokenDataset


def save_generated_tokens(tokens, output_path):
    """
    Save generated token tensors as both .npy arrays and diagnostic summary plots (.png).

    Args:
        tokens (torch.Tensor): Batch of generated tokens [Batch, N_tokens, Features]
        output_path (str or Path): Destination path for the visualization figure
    """
    tokens_np = tokens.detach().cpu().numpy()
    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True, parents=True)

    # Save raw array data
    np.save(output_path.with_suffix('.npy'), tokens_np)

    try:
        num_samples = min(tokens_np.shape[0], 4)
        fig, axes = plt.subplots(num_samples, 1, figsize=(10, 3 * num_samples))
        
        if num_samples == 1:
            axes = [axes]

        for i in range(num_samples):
            signal = tokens_np[i, :, 0] if tokens_np.ndim >= 3 else tokens_np[i]
            axes[i].plot(signal, color='teal', lw=1.2)
            axes[i].set_title(f"Sample {i} - Token Sequence Profile")
            axes[i].set_xlabel("Token Index")
            axes[i].set_ylabel("Value")
            axes[i].grid(True, linestyle='--', alpha=0.5)

        plt.tight_layout()
        fig.savefig(str(output_path), bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        print(f"Error generating token diagnostic figure: {e}")