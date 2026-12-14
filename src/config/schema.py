"""
Load model and training config files.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import yaml

@dataclass
class ModelConfig:
    checkpoint: str
    max_input_length: int = 512
    max_target_length: int = 128

@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    batch_size: int = 8
    num_epochs: int = 3
    output_dir: str = "checkpoints/run"
    num_beams_eval: int = 4

    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.0

@dataclass
class DataConfig:
    name: str  # "spider" | "wikisql"
    root_dir: str = ""
    train_limit: int | None = None
    eval_limit: int | None = None

@dataclass
class RunConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig

def _dict_to_dataclass(cls, d: dict):
    return cls(**d)

def load_run_config(model_yaml: str, training_yaml: str, data_yaml: str) -> RunConfig:
    """Loads and validates the three config files a run needs. Kept as three
    separate files (not one big YAML) so e.g. `training/base.yaml` can be
    reused unchanged across every model/dataset combination."""
    with open(model_yaml) as f:
        model_cfg = _dict_to_dataclass(ModelConfig, yaml.safe_load(f))
    with open(training_yaml) as f:
        training_cfg = _dict_to_dataclass(TrainingConfig, yaml.safe_load(f))
    with open(data_yaml) as f:
        data_cfg = _dict_to_dataclass(DataConfig, yaml.safe_load(f))
    return RunConfig(data=data_cfg, model=model_cfg, training=training_cfg)