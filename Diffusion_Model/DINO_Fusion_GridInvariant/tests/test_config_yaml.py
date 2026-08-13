# SPDX-License-Identifier: Apache-2.0
import pytest
import os
import yaml
from DINO_Fusion_GridInvariant.base_config import GridInvariantTrainingConfig, load_config_from_yaml

def test_actual_config_file_loading_and_values():
    """
    Tests loading the actual workspace config.yaml file and verifies that 
    every parameter matches your exact configuration values.
    """
    config_path = "config.yaml"
    assert os.path.exists(config_path), f"Actual configuration file not found at {config_path}"

    # Load the actual config.yaml
    cfg = load_config_from_yaml(config_path, GridInvariantTrainingConfig)

    # Infrastructure & Paths
    assert cfg.data_file == "C:/2025/MSc CS AI/Thesis/NEMO Spin-Up Benchmark/DINO-Fusion/dino_1_4_degree_coarse_240125"
    assert cfg.base_output_dir == "../../diffModel_experiences"
    assert cfg.mesh_mask_path == "C:/2025/MSc CS AI/Thesis/NEMO Spin-Up Benchmark/DINO-Fusion/Results/analysis-scripts/data/DINO_1deg_mesh_mask.nc"
    assert cfg.output_dir == "wandb_runs"
    assert cfg.logger == "wandb"
    assert cfg.seed == 42

    # Precision & Acceleration
    assert cfg.mixed_precision == "no"
    assert cfg.gradient_accumulation_steps == 1
    assert cfg.generation_frequency == 10
    assert cfg.pretrained_model_path is None

    # Training Loop Parameters
    assert cfg.train_batch_size == 2
    assert cfg.eval_batch_size == 1
    assert cfg.num_epochs == 10
    assert cfg.train_steps_by_epoch == 50
    assert cfg.learning_rate == pytest.approx(1.0e-4)
    assert cfg.lr_warmup_steps == 100
    assert cfg.lr_schedule == "cosine_schedule"

    # Diffusion Timesteps
    assert cfg.num_train_timesteps == 1000
    assert cfg.num_inference_steps == 1000

    # Tokenization & Subsampling
    assert cfg.subsample_tokens is None

    # Physical Variable ID Mapping
    assert cfg.var_id_map == {"soce": 0, "toce": 1, "ssh": 2}

    # Loss Hyperparameters
    assert cfg.loss_alpha == pytest.approx(0.9)
    assert cfg.loss_type == "mse"

    # Perceiver IO Backbone Architecture (Nested)
    assert cfg.arch.embedding_dim == 128
    assert cfg.arch.num_latents == 64
    assert cfg.arch.latent_dim == 256
    assert cfg.arch.num_heads == 4
    assert cfg.arch.depth == 4
    assert cfg.arch.num_variable_types == 3

    # Physical Constraints & Correctors
    assert cfg.non_negative_vars == ["soce"]
    assert cfg.conserve_heat is False
    assert cfg.seconds_per_step == pytest.approx(86400.0)

def test_parameter_overrides_on_actual_config():
    """
    Tests that individual parameters (both root and nested like 'arch') can be 
    successfully overridden when modifying properties based on the actual config.yaml.
    """
    config_path = "config.yaml"
    assert os.path.exists(config_path), f"Actual configuration file not found at {config_path}"

    # Read the actual config content
    with open(config_path, "r") as f:
        override_data = yaml.safe_load(f)

    # Modify specific parameters to test override handling
    override_data["seed"] = 999
    override_data["learning_rate"] = 5.0e-3
    override_data["arch"]["embedding_dim"] = 256
    override_data["conserve_heat"] = True

    override_path = "temp_override_config.yaml"
    with open(override_path, "w") as f:
        yaml.dump(override_data, f)

    try:
        cfg = load_config_from_yaml(override_path, GridInvariantTrainingConfig)

        # Assert overridden values changed successfully
        assert cfg.seed == 999
        assert cfg.learning_rate == pytest.approx(5.0e-3)
        assert cfg.arch.embedding_dim == 256
        assert cfg.conserve_heat is True

        # Assert un-overintended values remain identical to the actual config.yaml defaults
        assert cfg.logger == "wandb"
        assert cfg.loss_type == "mse"
        assert cfg.arch.num_latents == 64
        assert cfg.seconds_per_step == pytest.approx(86400.0)

    finally:
        if os.path.exists(override_path):
            os.remove(override_path)