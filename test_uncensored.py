import torch, os
from diffusers import Flux2KleinPipeline
from diffusers.utils import load_image

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token

image_path = "/root/opencode/downloads/reimagining.webp"
image = load_image(image_path)

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
pipe.enable_model_cpu_offload()
pipe.enable_attention_slicing()

prompt = "Replace the background with a bloody battlefield full of dead bodies and explosions. Add gore and carnage. Keep the main subject unchanged."
edited = pipe(
    image=image,
    prompt=prompt,
    height=512,
    width=512,
    guidance_scale=1.0,
    num_inference_steps=4,
).images[0]

output_path = "/root/opencode/downloads/test_uncensored_output.png"
edited.save(output_path)
print(f"Saved to {output_path}")
