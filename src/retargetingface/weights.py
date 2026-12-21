"""Fetch and validate the release tensors. Inference reads local files only."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from safetensors.torch import load_file
from torch import nn

RELEASE = "https://github.com/ShawnL1N/RetargetingFace/releases/download/v1.0.0"
HASHES = json.loads(
    Path(__file__).with_name("weights.json").read_text(encoding="utf-8")
)


def _verify(path: Path, filename: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != HASHES[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}. Check the release version.")


def download(directory: Path, targets: list[str]) -> None:
    """Download only the projector and requested targets, verifying before install."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(["projector", *targets]):
        filename = f"{name}.safetensors"
        if filename not in HASHES:
            raise ValueError(f"Unknown model: {name}")
        path = directory / filename
        if path.is_file():
            _verify(path, filename)
            print(f"Verified {path}")
            continue
        print(f"Downloading {filename}")
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with urlopen(f"{RELEASE}/{filename}", timeout=120) as response:
                with temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            _verify(temporary, filename)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_weights(module: nn.Module, directory: Path, name: str) -> None:
    filename = f"{name}.safetensors"
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run 'retargetingface download --weights \"{directory}\"'."
        )
    _verify(path, filename)
    module.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    module.eval().requires_grad_(False)
