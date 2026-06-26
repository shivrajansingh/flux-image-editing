import torch, os, gc

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from diffusers import Flux2KleinPipeline
from diffusers.utils import load_image

gc.collect()
# torch.cuda.empty_cache()

image_path = "images/image.png"
image = load_image(image_path)

pipe = Flux2KleinPipeline.from_pretrained(
    "technicalheist/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="balanced",
)
pipe.enable_attention_slicing()

prompt = "replace subject's skin tone to black, keep the subject original. Keep everything else unchanged."
edited = pipe(
    image=image,
    prompt=prompt,
    height=512,
    width=512,
    guidance_scale=1.0,
    num_inference_steps=4,
).images[0]

output_path = "output/image.png"
edited.save(output_path)
print(f"Saved to {output_path}")
