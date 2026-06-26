import torch, os
from diffusers import Flux2KleinPipeline
from diffusers.utils import load_image


image_path = "images/image.png"
image = load_image(image_path)

pipe = Flux2KleinPipeline.from_pretrained(
    "technicalheist/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
pipe.enable_model_cpu_offload()
pipe.enable_attention_slicing()

prompt = "Use the subject to put in a beach at sunset with golden sand and gentle waves. Keep the main subject unchanged."
edited = pipe(
    image=image,
    prompt=prompt,
    height=512,
    width=512,
    guidance_scale=1.0,
    num_inference_steps=4,
).images[0]

output_path = "output/generated.png"
edited.save(output_path)
print(f"Saved to {output_path}")
