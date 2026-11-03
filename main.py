#!/usr/bin/env python3
"""FLUX.2-klein-4B image editing / generation.

Edit the constants below, then run:

    python main.py

GENERATE_NEW_IMAGE = True ignores INPUT_IMAGE and makes an image from PROMPT
alone. Set it to False to edit INPUT_IMAGE.

Input paths resolve against this file's folder (or $PROJECT_DIR on Kaggle);
OUTPUT_DIR resolves against the current working directory, so on Kaggle the
result lands in /kaggle/working/output.
"""

import os
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
GENERATE_NEW_IMAGE = False  # True -> ignore INPUT_IMAGE, text-to-image

MODEL_ID = "technicalheist/FLUX.2-klein-4B"

INPUT_IMAGE = "images/image.png"  # used only when GENERATE_NEW_IMAGE is False
PROMPT = (
    "Put the subject on a beach at sunset with golden sand and gentle waves. "
    "Keep the main subject unchanged."
)

OUTPUT_DIR = "output"
OUTPUT_NAME = "flux.png"

WIDTH = 512
HEIGHT = 512
STEPS = 4
GUIDANCE = 1.0
SEED = 0
DTYPE = "bfloat16"  # bfloat16 | float16 | float32
# --------------------------------------------------------------------------

ROOT = (
    Path(os.environ["PROJECT_DIR"])
    if os.environ.get("PROJECT_DIR")
    else Path(__file__).resolve().parent
)
sys.path.insert(0, str(ROOT / "src"))

from flux_edit import Settings, run  # noqa: E402


def _input(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main() -> int:
    output = Path(OUTPUT_DIR).resolve() / OUTPUT_NAME
    settings = Settings(
        model_id=MODEL_ID,
        prompt=PROMPT,
        output=output,
        input_image=None if GENERATE_NEW_IMAGE else _input(INPUT_IMAGE),
        width=WIDTH,
        height=HEIGHT,
        steps=STEPS,
        guidance=GUIDANCE,
        seed=SEED,
        dtype=DTYPE,
    )

    print(f"mode   : {'text-to-image' if GENERATE_NEW_IMAGE else 'edit'}")
    print(f"prompt : {PROMPT}")
    if settings.input_image:
        print(f"input  : {settings.input_image}")
    print(f"output : {output}")

    saved = run(settings)
    print(f"saved  : {saved}")
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
