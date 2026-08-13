from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils.torch_utils import randn_tensor


class PerceiverTokenDiffusionPipeline(DiffusionPipeline):
    """Grid-invariant sampling pipeline reconciled for PerceiverDiffusion."""

    def __init__(self, denoiser, scheduler, constraints: Optional[List] = None):
        super().__init__()
        self.register_modules(denoiser=denoiser, scheduler=scheduler)
        self.constraints = constraints if constraints is not None else []

    @torch.no_grad()
    def __call__(
        self,
        coords_4d: torch.Tensor,
        var_ids: torch.Tensor,
        batch_size: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 1000,
        return_dict: bool = True,
    ) -> Union[Dict[str, torch.Tensor], Tuple]:

        # 1. Determine token count from coordinates
        num_tokens = coords_4d.shape[0] if coords_4d.dim() == 2 else coords_4d.shape[1]

        # 2. Initialize 1D scalar Gaussian noise: (B, N, 1)
        sequence_shape = (batch_size, num_tokens, 1)
        tokens = randn_tensor(sequence_shape, generator=generator, device=self.device)

        # 3. Ensure metadata tensors are on the pipeline device
        coords_4d = coords_4d.to(self.device)
        var_ids = var_ids.to(self.device)

        # 4. Set sampling schedule
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.progress_bar(self.scheduler.timesteps):
            # Format timestep batch vector
            timesteps = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            # 5. Corrected model call with all 4 spatial conditioning arguments
            model_output = self.denoiser(
                noisy_values=tokens,
                coords_4d=coords_4d,
                var_ids=var_ids,
                timesteps=timesteps,
            )

            # 6. Step x_t -> x_t-1
            tokens = self.scheduler.step(model_output, t, tokens, generator=generator).prev_sample

            # 7. Apply physical sequence constraints (e.g., zero-mean or land mask)
            for constraint in self.constraints:
                tokens = constraint.apply(tokens, t)

        if not return_dict:
            return (tokens,)

        return {"arrays": tokens}