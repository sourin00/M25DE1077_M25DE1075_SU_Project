"""Dataset download utilities.

RAVDESS — from Zenodo (https://zenodo.org/record/1188976)
CREMA-D — from public GitHub repo (https://github.com/CheyneyComputerScience/CREMA-D)
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

RAVDESS_URL = (
    "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
)
RAVDESS_ZIP = "Audio_Speech_Actors_01-24.zip"
RAVDESS_SIZE_MB = 208


def _download(url: str, dest: Path, chunk_size: int = 1 << 14) -> None:
    """Stream a URL to disk with a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                bar.update(len(chunk))


def download_ravdess(root: Path) -> None:
    """Download and extract RAVDESS speech-only audio."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / RAVDESS_ZIP

    # skip if already extracted
    actor_dirs = list(root.glob("Actor_*"))
    if len(actor_dirs) >= 24:
        print(f"[RAVDESS] Already extracted — found {len(actor_dirs)} actor folders at {root}")
        return

    if not zip_path.exists():
        print(f"[RAVDESS] Downloading ~{RAVDESS_SIZE_MB} MB from Zenodo…")
        _download(RAVDESS_URL, zip_path)
    else:
        print(f"[RAVDESS] Zip already present at {zip_path}")

    print(f"[RAVDESS] Extracting to {root}…")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)

    zip_path.unlink(missing_ok=True)
    print(f"[RAVDESS] Done. Actors extracted at {root}")


def download_cremad(root: Path) -> None:
    """Clone CREMA-D repo (AudioWAV subset) using git shallow clone.

    The AudioWAV folder is ~3.5 GB, so this can take a while on first use.
    """
    root = Path(root)
    audiowav = root / "AudioWAV"

    if audiowav.exists() and len(list(audiowav.glob("*.wav"))) > 7000:
        print(f"[CREMA-D] Already present at {audiowav}")
        return

    import subprocess

    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        shutil.rmtree(root)

    print("[CREMA-D] Cloning public repository (shallow clone)…")
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/CheyneyComputerScience/CREMA-D.git",
        str(root),
    ])

    if not audiowav.exists():
        print("[CREMA-D] WARNING: AudioWAV folder not found after clone.", file=sys.stderr)
    else:
        n = len(list(audiowav.glob("*.wav")))
        print(f"[CREMA-D] Done. Found {n} wav files.")
