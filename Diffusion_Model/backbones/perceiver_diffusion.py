import torch
import torch.nn as nn
import torch.nn.functional as F

class CoordinateEmbedding(nn.Module):
    """
    Maps 3D unit sphere spatial coordinates (x,y,z) into latent feature space.
    Derived from SAMUDRA's samudra_mini.py approach
    """
    def __init__(self, coordinate_dim: int = 3, hidden_dim: int = 256, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(coordinate_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)

class TimestepEmbedding(nn.Module):
    """
    Maps the scalar diffusion timestep t into a continuous embedding vector to condition the attention blocks
    on the denoising schedule 
    """
    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        t_float = timesteps.unsqueeze(-1).float()
        return self.net(t_float)

class PerceiverIOBlock(nn.Module):
    """   
    Native PyTorch implementation of Perceiver IO components
    Cross Attention: Latents query the input tokens
    Self-Attention: Latent process information internally over multiple blocks
    Cross Attention: Target output queries read out from the updated latents
    """
    def __init__(self, dim: int, num_latents: int = 128, latent_dim: int = 512, num_heads: int = 8, depth: int = 6):
        super().__init__()
        # Learnable latent bottleneck query
        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim))

        # Linear projection to map input dimensions to latent dimensions if they mismatch
        self.input_to_latent_proj = nn.Linear(dim, latent_dim) if dim != latent_dim else nn.Identity()

        # Encoder Cross-Attention: Latents (Q) attend to Input tokens (K,V)
        self.enc_cross_attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=num_heads, batch_first=True)
        self.enc_ln1 = nn.LayerNorm(latent_dim)
        self.enc_ln2 = nn.LayerNorm(latent_dim)

        # Latent Self Attention Blocks (Transformer Layers)
        self.self_attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=num_heads,
                dim_feedforward=latent_dim*2,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ) for _ in range(depth)
        ])

        # Decoder Cross Attention: Output Queries (Q) attend to Updated Latents (K,V)
        self.dec_cross_attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=num_heads, batch_first=True)
        self.dec_ln1 = nn.LayerNorm(latent_dim)
        self.dec_query_proj = nn.Linear(dim, latent_dim) if dim != latent_dim else nn.Identity()
    
    def forward(self, x: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """ 
        Args:
            x: Input tokens tensor [Batch, Tokens, Dim]
            queries: Target coordinate queries [Batch, Tokens, Dim]
        """
        B, N, _ = x.shape

        # Initialize learnable latents for the current batch: [B, num_latents, latent_dim]
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)

        # Encoder Cross-Attention: Latents query the inputs
        x_proj = self.input_to_latent_proj(x)
        attn_out, _ = self.enc_cross_attn(query=latents, key=x_proj, value=x_proj)
        latents = self.enc_ln1(latents + attn_out)

        # Latent Self-Attention (Processing bottleneck)
        for layer in self.self_attn_layers:
            latents = layer(latents)

        # Decoder Cross Attention: Output queries decode from the latents
        q_proj = self.dec_query_proj(queries)
        dec_out, _ = self.dec_cross_attn(query=q_proj, key=latents, value=latents)
        out = self.dec_ln1(q_proj + dec_out)
        return out
    
class PerceiverDiffusion(nn.Module):
    """
    A grid-invariant denoising backbone that replaces DINO-Fusion's 2D UNet
    Processes arbitrary, unstructured tokens using native PyTorch attention blocks
    """
    def __init__(self, in_channels: int = 37, embedding_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim

        # Linear projections to transition between channel spaces
        self.input_projection = nn.Linear(in_channels, embedding_dim)
        self.output_projection = nn.Linear(512, in_channels)

        # Spatial coordinate and diffusion timesteps embedders
        self.coordinate_embedder = CoordinateEmbedding(coordinate_dim=3, hidden_dim=256, out_dim=embedding_dim)
        self.time_embedder = TimestepEmbedding(embedding_dim=embedding_dim)

        # Core processing network
        self.perceiver = PerceiverIOBlock(
            dim=embedding_dim,
            num_latents=128,
            latent_dim=512,
            num_heads=8,
            depth=6
        )

    def forward(self, noisy_tokens: torch.Tensor, timesteps: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            noisy_tokens: Tensor of shape [Batch, Tokens, Channels] (Channels=37) 
            timesteps: Tensor of shape [Batch] containing the current diffusion step
            coords: Tensor of shape [Batch, Tokens, 3] or [Tokens, 3] (3D Cartesian coordinates)
        """
        B, N, C = noisy_tokens.shape

        # Project the raw input channels to embedding dimensions
        token_features = self.input_projection(noisy_tokens)
        
        # Compute spatial and temporal embeddings
        if coords.dim() == 2:
            coord_embeddings = self.coordinate_embedder(coords).unsqueeze(0).expand(B, -1, -1)
        else:
            coord_embeddings = self.coordinate_embedder(coords)

        # TimestepEmbedding internally handles unsqueezing/casting
        time_embeddings = self.time_embedder(timesteps).unsqueeze(1) # [B, 1, embedding_dim]

        # Fuse embeddings to construct a coordinate-conditioned representation
        x = token_features + coord_embeddings + time_embeddings
        
        # Run through the Perceiver IO blocks using coordinate embeddings as target queries
        latent_out = self.perceiver(x, queries=coord_embeddings) # [B, N, 512]

        # Project to physical channel dimensions
        pred_noise = self.output_projection(latent_out) # [B, N, C]
        return pred_noise