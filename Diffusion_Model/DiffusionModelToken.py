import torch
import torch.nn as nn
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from physics.loss_functions import DynamicLoss

class DiffusionModelToken(nn.Module):
    """
    A modular training wrapper for grid invariant token diffusion
    Coordinates the PerceiverDiffusion backbone, the forward noise schedule, and
    SAMUDRA style dynamic weighted loss 

    """
    def __init__(self,backbone: nn.Module, scheduler: DDPMScheduler, loss_type: str = "mse"):
        super().__init__()
        self.backbone = backbone
        self.scheduler = scheduler

        # Initialize the channel balancer to stabilize the 37 levels
        self.criterion = DynamicLoss(num_channels = backbone.in_channels, loss_type = loss_type)
    
    def forward(self, clean_tokens: torch.Tensor, coords: torch. Tensor) -> torch.Tensor:
        """
        Executes a single forward training step
        Adds Gaussian noise to clean tokens via the DDPM Schedule
        Predicts the noise residual using coordinate conditioning
        Calculates the dynamically balanced channel loss
        
        
        Args: 
        clean_tokens: Target ocean state tokens [Batch, Tokens, Channels]
        coords: 3D Cartesian coordinates of the tokens [Batch, Tokens, 3] or [Tokens, 3]
        Scalar loss value for optimization
        
        """

        B, N, C = clean_tokens.shape
        device = clean_tokens.device

        #Sample a random timstep for each batch element
        timesteps= torch.randint( 0, self.scheduler.config.num_train_timesteps, (B,), device=device, dtype=torch.long)

        #Generate random Gaussian noise matching the token layout
        noise = torch.randn_like(clean_tokens)

        #Add noise to the clean tokens at the specified timesteps ( Forward Diffusion)
        noisy_tokens = self.scheduler.add_noise(clean_tokens, noise, timesteps)

        #Predict noise residual grid-invariant backbone
        predicted_noise = self.backbone(noisy_tokens = noisy_tokens, timesteps = timesteps, coords = coords)

        #Compute the channel- weighted loss
        loss = self.criterion(predicted_noise, noise)
        return loss



