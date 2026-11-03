"""FLUX.2-klein loading and inference.

The model handles both text-to-image (``image=None``) and editing (pass an
image), so one pipeline covers both modes.
"""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from diffusers.utils import load_image

from .settings import Settings

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load(model_id: str, dtype: str = "bfloat16") -> Flux2KleinPipeline:
    """Load the pipeline with the memory savings a 16 GB T4 needs."""
    pipe = Flux2KleinPipeline.from_pretrained(
        model_id,
        torch_dtype=_DTYPES[dtype],
        low_cpu_mem_usage=True,
    )
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()
    return pipe


def run(settings: Settings) -> Path:
    """Generate or edit one image and save it to ``settings.output``."""
    if settings.input_image is not None and not settings.input_image.exists():
        raise FileNotFoundError(f"input image not found: {settings.input_image}")

    pipe = load(settings.model_id, settings.dtype)
    image = None if settings.input_image is None else load_image(str(settings.input_image))

    result = pipe(
        image=image,
        prompt=settings.prompt,
        height=settings.height,
        width=settings.width,
        guidance_scale=settings.guidance,
        num_inference_steps=settings.steps,
        generator=torch.Generator("cpu").manual_seed(settings.seed),
    ).images[0]

    out = Path(settings.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.save(out)
    return out
