"""Settings for the FLUX.2-klein pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Settings:
    """One FLUX.2-klein job."""

    model_id: str
    prompt: str
    output: Path
    # None -> text-to-image. A path -> edit that image.
    input_image: Optional[Path] = None
    width: int = 512
    height: int = 512
    steps: int = 4
    guidance: float = 1.0
    seed: int = 0
    dtype: str = "bfloat16"
