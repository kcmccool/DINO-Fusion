# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn as nn
import math
from typing import Optional


class CoordinateEmbedding(nn.Module):
    """
    Maps continuous coordinates into a higher-dimensional sinusoidal Fourier space 
    before passing them through an MLP.
    """
    def __init__(
        self,
        in_dim: int = 4,
        num_bands: int = 48, # Increased to maintain smooth log-spacing
        max_freq: float = 256.0, # Increased for 1-deg global resolution (Nyquist ~ 180)
        hidden_dim: Optional[int] = None,
        out_dim: int = 256,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_bands = num_bands

        if hidden_dim is None:
            hidden_dim = out_dim * 2

        freqs = (
            torch.logspace(0.0, torch.log10(torch.tensor(max_freq)), num_bands)
            * torch.pi
        )
        self.register_buffer("freqs", freqs)

        expanded_dim = in_dim + (in_dim * num_bands * 2)

        self.net = nn.Sequential(
            nn.Linear(expanded_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        orig_shape = coords.shape[:-1] 
        
        coords_expanded = coords.unsqueeze(-1)
        scaled = coords_expanded * self.freqs 

        sin_feat = torch.sin(scaled)
        cos_feat = torch.cos(scaled)

        sin_flat = sin_feat.reshape(*orig_shape, self.in_dim * self.num_bands)
        cos_flat = cos_feat.reshape(*orig_shape, self.in_dim * self.num_bands)

        x = torch.cat([coords, sin_flat, cos_flat], dim=-1)
        return self.net(x)


class TimestepEmbedding(nn.Module):
    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(
            torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
            * -emb
        )
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)

        fourier_features = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return self.net(fourier_features).unsqueeze(1)


# --- LOCAL SPATIAL BIAS (DISABLED/COMMENTED OUT FOR GRID-INVARIANCE & O(N) LINEAR SCALING) ---
# class LocalSpatialBias(nn.Module):
#     def __init__(self, dim: int, k: int = 8, cache_knn: bool = True):
#         super().__init__()
#         self.k = k
#         self.cache_knn = cache_knn
#         self.mlp = nn.Sequential(
#             nn.Linear(dim * 2, dim),
#             nn.GELU(),
#             nn.Linear(dim, dim)
#         )
#         self.cached_knn_idx = None
#
#     def forward(
#         self, 
#         coords: torch.Tensor, 
#         features: torch.Tensor, 
#         knn_idx: Optional[torch.Tensor] = None
#     ) -> torch.Tensor:
#         B, N, _ = coords.shape
#         k = self.k
#
#         if knn_idx is None:
#             if self.cache_knn and self.cached_knn_idx is not None and self.cached_knn_idx.shape[1] == N:
#                 knn_idx = self.cached_knn_idx.expand(B, -1, -1)
#             else:
#                 with torch.no_grad():
#                     single_coords = coords[0:1]
#                     dist = torch.cdist(single_coords, single_coords)
#                     _, idx = torch.topk(dist, k=k+1, largest=False, dim=-1)
#                     knn_idx_single = idx[:, :, 1:k+1]
#
#                 if self.cache_knn:
#                     self.cached_knn_idx = knn_idx_single.detach()
#                 knn_idx = knn_idx_single.expand(B, -1, -1)
#
#         batch_indices = torch.arange(B, device=coords.device).view(-1, 1, 1)
#         neighbor_features = features[batch_indices, knn_idx]
#         center_features = features.unsqueeze(2)
#         local_gradients = neighbor_features - center_features
#         edge_features = torch.cat(
#             [center_features.expand(-1, -1, k, -1), local_gradients], 
#             dim=-1
#         )
#         edge_features = self.mlp(edge_features)
#         local_context, _ = torch.max(edge_features, dim=2)
#         return features + local_context


class PerceiverIOBlock(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_latents: int = 512, # Increased from 128 to relieve information bottleneck
        latent_dim: int = 512,
        num_heads: int = 8,
        depth: int = 6,
    ):
        super().__init__()
        self.latents = nn.Parameter(
            torch.randn(num_latents, latent_dim) / (latent_dim**0.5)
        )

        self.input_ln = nn.LayerNorm(dim)
        self.latent_enc_ln = nn.LayerNorm(latent_dim)
        self.query_ln = nn.LayerNorm(dim)
        self.latent_dec_ln = nn.LayerNorm(latent_dim)

        self.input_to_latent_proj = (
            nn.Linear(dim, latent_dim) if dim != latent_dim else nn.Identity()
        )
        self.dec_query_proj = (
            nn.Linear(dim, latent_dim) if dim != latent_dim else nn.Identity()
        )
        self.dec_out_proj = (
            nn.Linear(latent_dim, dim) if dim != latent_dim else nn.Identity()
        )

        self.enc_cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim, num_heads=num_heads, batch_first=True
        )

        self.self_attn_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=latent_dim,
                    nhead=num_heads,
                    dim_feedforward=latent_dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )

        self.dec_cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim, num_heads=num_heads, batch_first=True
        )

    def forward(self, x: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)

        # 1. Encode
        x_proj = self.input_to_latent_proj(self.input_ln(x))
        latents_norm = self.latent_enc_ln(latents)
        attn_out, _ = self.enc_cross_attn(
            query=latents_norm, key=x_proj, value=x_proj
        )
        latents = latents + attn_out

        # 2. Process
        for layer in self.self_attn_layers:
            latents = layer(latents)

        # 3. Decode
        q_proj = self.dec_query_proj(self.query_ln(queries))
        latents_dec_norm = self.latent_dec_ln(latents)
        dec_out, _ = self.dec_cross_attn(
            query=q_proj, key=latents_dec_norm, value=latents_dec_norm
        )
        
        out = self.dec_out_proj(q_proj + dec_out)
        return out


class PerceiverDiffusion(nn.Module):
    def __init__(
        self,
        num_variable_types: int = 3,
        embedding_dim: int = 256,
        num_latents: int = 512,
        latent_dim: int = 512,
        num_heads: int = 8,
        depth: int = 6,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.value_projection = nn.Linear(1, embedding_dim)
        self.var_id_embedding = nn.Embedding(num_variable_types, embedding_dim)
        
        self.input_proj = nn.Linear(embedding_dim * 4, embedding_dim)
        self.query_proj = nn.Linear(embedding_dim * 4, embedding_dim)
        
        self.output_projection = nn.Linear(embedding_dim, 1)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

        self.coordinate_embedder = CoordinateEmbedding(
            in_dim=4,
            num_bands=48,
            max_freq=256.0,
            hidden_dim=embedding_dim * 2,
            out_dim=embedding_dim,
        )
        
        # LocalSpatialBias commented out for grid invariance and memory safety
        # self.local_bias = LocalSpatialBias(dim=embedding_dim, k=8, cache_knn=True)
        self.time_embedder = TimestepEmbedding(embedding_dim=embedding_dim)

        self.perceiver = PerceiverIOBlock(
            dim=embedding_dim,
            num_latents=num_latents,
            latent_dim=latent_dim,
            num_heads=num_heads,
            depth=depth,
        )

    def forward(
        self,
        noisy_values: torch.Tensor,
        coords_4d: torch.Tensor,
        var_ids: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = noisy_values.shape

        val_features = self.value_projection(noisy_values)

        if var_ids.dim() == 1:
            var_features = self.var_id_embedding(var_ids).unsqueeze(0).expand(B, -1, -1)
        else:
            var_features = self.var_id_embedding(var_ids)

        if coords_4d.dim() == 2:
            coords_expanded = coords_4d.unsqueeze(0).expand(B, -1, -1)
        else:
            coords_expanded = coords_4d
            
        coord_embeddings = self.coordinate_embedder(coords_expanded)
        # BYPASSED LocalSpatialBias: Fourier coordinate embeddings handle continuous spatial position
        # coord_embeddings = self.local_bias(coords_expanded, coord_embeddings)

        time_embeddings = self.time_embedder(timesteps).expand(-1, N, -1)

        raw_input = torch.cat([val_features, var_features, coord_embeddings, time_embeddings], dim=-1)
        input_tokens = self.input_proj(raw_input)
        
        raw_query = torch.cat([val_features, var_features, coord_embeddings, time_embeddings], dim=-1)
        query_tokens = self.query_proj(raw_query)

        latent_out = self.perceiver(x=input_tokens, queries=query_tokens)
        pred_noise = self.output_projection(latent_out)

        return pred_noise