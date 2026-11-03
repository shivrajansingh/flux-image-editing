# FLUX.2-klein-4B image editing / generation

Edit an image, or generate a new one from a prompt, with
`technicalheist/FLUX.2-klein-4B` (diffusers `Flux2KleinPipeline`).

## Layout

```
main.py                 constants + entry point
src/flux_edit/
  settings.py           Settings dataclass
  pipeline.py           load + run (text-to-image or edit)
images/image.png        sample input
push.py                 publish to Kaggle
kaggle/                 generated notebook, metadata, downloaded outputs
```

## Run

```bash
python main.py
```

| Constant | Meaning |
|---|---|
| `GENERATE_NEW_IMAGE` | `True` -> text-to-image, `INPUT_IMAGE` is ignored. `False` -> edit `INPUT_IMAGE`. |
| `INPUT_IMAGE` | Reference image, resolved against this folder (or `$PROJECT_DIR`). |
| `PROMPT` | Edit instruction or generation prompt. |
| `OUTPUT_DIR`, `OUTPUT_NAME` | Resolved against the current directory. |
| `WIDTH`, `HEIGHT`, `STEPS`, `GUIDANCE`, `SEED`, `DTYPE` | Sampling knobs. |
| `MODEL_ID` | Hugging Face repo to load. |

Requirements: `pip install torch diffusers transformers accelerate pillow`
(diffusers >= 0.39 for `Flux2KleinPipeline`).

Memory: the pipeline uses `enable_model_cpu_offload()` + attention slicing, so a
16 GB T4 works at 512x512. `1024x1024` needs more VRAM.

## Kaggle

```bash
python push.py              # upload code if it changed, push + run on GPU
python push.py --wait       # block until the run finishes
python push.py --download   # fetch /kaggle/working/output into kaggle/outputs/
python push.py --force      # re-upload the code dataset even if unchanged
```

Each push appends a version to the same notebook
(<https://www.kaggle.com/code/bindassnix/flux-image-editing>) and runs on GPU
T4 x2. The notebook clones `technicalheist/flux-image-editing` from GitHub; the
read-only token is read from `../.github_token` and embedded in the private notebook.
