"""Validated project configuration."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

ROOT = Path(__file__).resolve().parents[1]


class Config(BaseModel):
    """Data and training settings shared by pipeline entry points."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)
    seed: int = Field(ge=0)
    n_top_genes: PositiveInt
    n_neighbors: int = Field(ge=2)
    grid_res: int = Field(ge=2)
    hidden_dim: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    lr: float = Field(gt=0)
    epochs: PositiveInt
    lambda_fate: float = Field(ge=0)
    lambda_l1: float = Field(ge=0)


def load_config(path: Path = ROOT / "config/config.yaml") -> Config:
    """Read and validate YAML settings.

    Args:
        path: Configuration file.

    Returns:
        Validated settings.
    """
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
