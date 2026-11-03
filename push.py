#!/usr/bin/env python3
"""Push flux-image-editing to Kaggle.

    python push.py              # commit+push this repo, then push + run the notebook
    python push.py --no-commit  # push the notebook without committing local changes
    python push.py --wait       # also wait for the run to finish
    python push.py --download   # fetch the run output into kaggle/outputs/

The notebook clones this repo from GitHub, so there is no Kaggle dataset.
Private repo: add a `GITHUB_TOKEN` secret in the notebook settings on kaggle.com.
Public repo: nothing to do, the anonymous clone works.

Every push targets the same kernel id, so Kaggle appends a version to the same
notebook instead of creating a new one.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
KAGGLE = PROJECT / "kaggle"

KERNEL_ID = "bindassnix/flux-image-editing"
TITLE = "Flux Image Editing"
REPO = "technicalheist/flux-image-editing"
DEST = "/kaggle/working/flux-image-editing"

SETUP = r"""
import glob, os, pathlib, subprocess, sys

os.environ["HF_HOME"] = "/kaggle/temp/hf"          # 16 GB of weights stay out of the output

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "diffusers", "transformers", "accelerate", "pillow", "safetensors"],
               check=True)
try:
    from diffusers import Flux2KleinPipeline  # noqa: F401
except ImportError:                                # pipeline not in the release yet
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "git+https://github.com/huggingface/diffusers.git"], check=True)

# Code comes from GitHub, not a Kaggle dataset.
REPO = "technicalheist/flux-image-editing"
DEST = "/kaggle/working/flux-image-editing"
token = ""
try:
    from kaggle_secrets import UserSecretsClient
    _client = UserSecretsClient()
    try:
        token = _client.get_secret("GITHUB_TOKEN")
    except Exception:
        try:
            print("attached secrets:", list(_client.get_secrets().keys()))
        except Exception as exc:
            print("could not list secrets:", exc)
except Exception as exc:
    print("kaggle_secrets unavailable:", exc)
if not token:
    print("no GITHUB_TOKEN -> anonymous clone (public repos only)")

url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else f"https://github.com/{REPO}.git"
subprocess.run(["git", "clone", "--depth", "1", url, DEST], check=True)
subprocess.run(["git", "-C", DEST, "remote", "set-url", "origin",
                f"https://github.com/{REPO}.git"], check=True)

os.environ["PROJECT_DIR"] = DEST
os.chdir("/kaggle/working")
pathlib.Path("output").mkdir(exist_ok=True)
!nvidia-smi
print("PROJECT_DIR =", DEST)
"""

LIST_CELL = """
import glob, os
for path in sorted(glob.glob("/kaggle/working/output/*")):
    print(f"{os.path.getsize(path)/1e6:8.2f} MB  {path}")
"""


def sh(cmd, check=True, quiet=False):
    if not quiet:
        print("$ " + " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run([str(c) for c in cmd], text=True, capture_output=True)
    out = (res.stdout or "") + (res.stderr or "")
    if not quiet and out.strip():
        print(out.strip(), flush=True)
    if check and res.returncode != 0:
        raise SystemExit(f"command failed ({res.returncode}): {' '.join(map(str, cmd))}")
    return res


def git(*args, check=True, quiet=False):
    res = subprocess.run(
        ["git", "-C", str(PROJECT), *args],
        text=True,
        capture_output=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    if out and not quiet:
        print(out, flush=True)
    if check and res.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed ({res.returncode})")
    return res


def sync_code(commit: bool = True) -> None:
    """Commit and push the repo so the notebook clones the latest code."""
    dirty = bool(git("status", "--porcelain", quiet=True).stdout.strip())
    if dirty:
        if not commit:
            print("warning: local changes are NOT committed, so Kaggle will run the old code",
                  file=sys.stderr)
        else:
            git("add", "-A")
            git("commit", "-m", "kaggle sync " + time.strftime("%Y-%m-%d %H:%M:%S"))
    branch = git("rev-parse", "--abbrev-ref", "HEAD", quiet=True).stdout.strip()
    has_upstream = git("rev-parse", "--abbrev-ref", f"{branch}@{{u}}",
                       check=False, quiet=True).returncode == 0
    if has_upstream:
        git("push")
    else:
        git("push", "-u", "origin", branch)


def notebook() -> dict:
    main_src = (PROJECT / "main.py").read_text(encoding="utf-8")

    def cell(kind, text):
        return {
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(keepends=True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {}),
        }

    return {
        "cells": [
            cell("markdown", f"# {TITLE}\n\nCode is cloned from GitHub. Edit the constants "
                             f"in the last code cell and use *Save & Run All* -- Kaggle "
                             f"appends a new version of this notebook.\n"),
            cell("markdown", "## Setup (dependencies, clone, GPU)\n"),
            cell("code", SETUP.strip("\n") + "\n"),
            cell("markdown", "## Parameters + run (`main.py`)\n"),
            cell("code", main_src),
            cell("markdown", "## Output\n"),
            cell("code", LIST_CELL.strip("\n") + "\n"),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def push() -> None:
    KAGGLE.mkdir(exist_ok=True)
    (KAGGLE / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": KERNEL_ID,
                "title": TITLE,
                "code_file": "notebook.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",  # GPU T4 x2
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (KAGGLE / "notebook.ipynb").write_text(
        json.dumps(notebook(), indent=1) + "\n", encoding="utf-8"
    )
    sh(["kaggle", "kernels", "push", "-p", KAGGLE])


def wait(timeout_min: int = 120) -> None:
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        res = sh(["kaggle", "kernels", "status", KERNEL_ID], quiet=True, check=False)
        line = (res.stdout or res.stderr or "").strip()
        print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
        low = line.lower()
        if "complete" in low or "error" in low or "cancel" in low:
            return
        time.sleep(30)


def download() -> None:
    dest = KAGGLE / "outputs"
    dest.mkdir(parents=True, exist_ok=True)
    sh(["kaggle", "kernels", "output", KERNEL_ID, "-p", dest])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-commit", action="store_true", help="do not commit local changes")
    ap.add_argument("--wait", action="store_true", help="wait for the run to finish")
    ap.add_argument("--download", action="store_true", help="download the run output")
    args = ap.parse_args()

    if not args.download or args.wait:
        sync_code(commit=not args.no_commit)
        push()
    if args.wait:
        wait()
    if args.download:
        download()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
