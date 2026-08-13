# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field, fields, is_dataclass
from typing import List, Dict, Optional
import os
import yaml


def load_config_from_yaml(yaml_path: str, config_cls):
    """
    Loads a YAML configuration file and instantiates a dataclass config_cls,
    automatically handling nested dataclasses (such as ArchConfig).
    """
    with open(yaml_path, "r") as f:
        yaml_data = yaml.safe_load(f) or {}

    def parse_field(cls, data):
        if not is_dataclass(cls) or not isinstance(data, dict):
            return data
        
        field_types = {f.name: f.type for f in fields(cls)}
        init_args = {}
        for key, val in data.items():
            if key in field_types:
                expected_type = field_types[key]
                # Recursively instantiate nested dataclasses if applicable
                if is_dataclass(expected_type) and isinstance(val, dict):
                    init_args[key] = parse_field(expected_type, val)
                else:
                    init_args[key] = val
            else:
                # Fallback for extra keys if any
                init_args[key] = val
        return cls(**init_args)

    return parse_field(config_cls, yaml_data)


@dataclass
class BaseConfig:
    """Base infrastructure and IO configuration."""
    data_file: str = "/cluster/home/cuc/as121/DINO_Fusion_Grid_Invariant/DINO-Fusion/dino_1_4_degree_coarse_240125/"
    base_output_dir: str = "/cluster/home/cuc/as121/DINO_Fusion_Grid_Invariant/grid_inv_final/"                                                                                                            
    mesh_mask_path: str = "/cluster/home/cuc/as121/DINO_Fusion_Grid_Invariant/DINO-Fusion/Results/analysis-scripts/data/DINO_1deg_mesh_mask.nc"
    output_dir: str = "grid_inv_final"  # WandB run ID directory name
    logger: str = 'null'
    seed: int = 42
    
    # Precision & Acceleration
    mixed_precision: str = "fp16"  # "no" (fp32) or "fp16" / "bf16"
    gradient_accumulation_steps: int = 1
    generation_frequency: int = 50
    pretrained_model_path: Optional[str] = None


@dataclass
class PerceiverArchConfig:
    """Perceiver IO Model Architecture Parameters (Aligned with config.yaml)."""
    embedding_dim: int = 128       # Feature projection dimension
    num_latents: int = 128         # Fixed bottleneck latent sequence length
    latent_dim: int = 256          # Vector dimension inside latent self-attention
    num_heads: int = 8             # Attention heads
    depth: int = 6                 # Transformer self-attention layers
    num_variable_types: int = 3    # Distinct physical fields (e.g., SOCE, TOCE, SSH)


@dataclass
class GridInvariantTrainingConfig(BaseConfig):
    """Grid-Invariant Training Configuration."""
    # Training Loop Parameters
    train_batch_size: int = 6
    eval_batch_size: int = 6
    num_epochs: int = 840
    train_steps_by_epoch: int = 200
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 500
    lr_schedule: str = 'cosine_schedule'

    # Diffusion Timesteps
    num_train_timesteps: int = 1000
    num_inference_steps: int = 1000

    # Grid-Invariant Tokenization Settings
    subsample_tokens: Optional[int] = None  # Set to None to train on full ocean domain
    
    # Physical Variable ID Mapping
    var_id_map: Dict[str, int] = field(
        default_factory=lambda: {"soce": 0, "toce": 1, "ssh": 2}
    )

    # Dynamic Masked Loss Hyperparameters
    loss_alpha: float = 0.9        # EMA momentum for running variance tracking
    loss_type: str = "mse"         # "mse" or "l1"

    # Perceiver IO Backbone Architecture
    arch: PerceiverArchConfig = field(default_factory=PerceiverArchConfig)
    fields: Optional[Dict[str, List[int]]] = field(
        default_factory=lambda: {
            "toce": None,
            "soce": None,
            "ssh": None
        }
    )

    # Physical Constraints & Correctors
    non_negative_vars: List[str] = field(default_factory=lambda: ["soce"])
    conserve_heat: bool = False
    seconds_per_step: float = 86400.0  # Daily timestep delta for heat conservation

    @classmethod
    def from_yaml(cls, yaml_path: str = "config.yaml"):
        """Loads configuration dynamically from a YAML file with fallback to defaults."""
        if os.path.exists(yaml_path):
            print(f"Loading configuration overrides from {yaml_path}...")
            return load_config_from_yaml(yaml_path, cls)
        print("Warning: config.yaml not found. Using default base_config values.")
        return cls()


# =============================================================================
# EXPERIMENT VARIANTS (Sub-configurations)
# =============================================================================

@dataclass
class SSHTrainingConfig(GridInvariantTrainingConfig):
    """Single-field SSH experiment."""
    var_id_map: Dict[str, int] = field(default_factory=lambda: {"ssh": 0})
    arch: PerceiverArchConfig = field(
        default_factory=lambda: PerceiverArchConfig(num_variable_types=1)
    )


@dataclass
class FullDomainConfig(GridInvariantTrainingConfig):
    """Full-resolution ocean domain training (No subsampling)."""
    subsample_tokens: Optional[int] = None
    train_batch_size: int = 1  # Reduced batch size due to memory load of full sequence
    gradient_accumulation_steps: int = 4


@dataclass
class FineTuningConfig(GridInvariantTrainingConfig):
    """Fine-tuning experiment from a pre-trained checkpoint."""
    pretrained_model_path: str = "../../diffModel_experiences/vh9dn5be/checkpoints/best.pt"
    learning_rate: float = 1e-5