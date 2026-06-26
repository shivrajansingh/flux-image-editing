# FLUX.2-klein-4B Image Editing Guide

## Model
- **Model**: `black-forest-labs/FLUX.2-klein-4B`
- **Pipeline**: `Flux2KleinPipeline` (diffusers)
- **License**: Apache 2.0
- **Size**: 4 billion parameters (~8 GB in bf16)
- **Requires**: diffusers >= 0.39.0 (git version may be needed)

## Hardware Requirements
- **Minimum**: 8 GB VRAM (with `enable_model_cpu_offload()`)
- **Comfortable**: 12-16 GB VRAM
- **Tested on**: 1x Tesla T4 (14.6 GB) with CPU offload

## Setup

### Dependencies
```bash
pip install torch diffusers transformers accelerate pillow
```

For git version of diffusers (if pipeline is not in release):
```bash
pip install git+https://github.com/huggingface/diffusers.git
```

### Authentication
For gated models, export your HuggingFace token:
```bash
export HF_TOKEN=hf_your_token_here
```

## Usage

### Basic Script
```python
import torch
from diffusers import Flux2KleinPipeline
from diffusers.utils import load_image

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
pipe.enable_model_cpu_offload()  # essential for T4/12GB GPUs
pipe.enable_attention_slicing()  # reduces peak memory

image = load_image("input.png")
edited = pipe(
    image=image,
    prompt="your editing instruction here",
    height=512,       # 1024 works with more VRAM
    width=512,
    guidance_scale=1.0,
    num_inference_steps=4,  # 4-8 steps recommended
).images[0]
edited.save("output.png")
```

### Inference Parameters
| Parameter | Default | Notes |
|-----------|---------|-------|
| `height`/`width` | 512 | 1024 needs ~16 GB VRAM |
| `num_inference_steps` | 4 | Higher = better quality, slower |
| `guidance_scale` | 1.0 | 1.0 is typical for this model |

### Memory Optimization Tips
- `enable_model_cpu_offload()` — offloads unused components to CPU (saves ~4-6 GB)
- `enable_attention_slicing()` — computes attention in slices (saves ~2-3 GB)
- Use 512x512 instead of 1024x1024 (saves ~4 GB in attention intermediates)
- `torch_dtype=torch.bfloat16` — half precision (saves ~50% model memory)

### GPU Memory Usage Breakdown (512x512, 4 steps, with offload)
| Component | VRAM |
|-----------|------|
| Transformer (bf16) | ~8 GB |
| Attention intermediates | ~2-3 GB |
| Text encoder (transient) | ~2 GB |
| **Total** | ~10-12 GB |

## Notes
- The model has **no built-in content filters or safety checkers**
- Cached locally at `~/.cache/huggingface/` after first download
- Inference takes ~1 minute on T4 (4 steps, 512x512)
- Prompt describes the desired edit; the model modifies the input image accordingly
