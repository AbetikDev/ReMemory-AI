"""Pinned weights of DISK + LightGlue and LaMa: where they live, how to fetch and check them (TZ 11.2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path


@dataclass(frozen=True)
class Weight:
    file_name: str  # the name kornia looks for in the torch cache
    url: str
    sha256: str


WEIGHTS = (
    Weight(
        "depth-save.pth",
        "https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth",
        "9c2ee4ded238892dfa51569941372601e35e4a74aa6f84ea80053d2ab1c07abe",
    ),
    Weight(
        "disk_lightglue_v0-1_arxiv-pth",
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth",
        "b5b21d47ea24f2c5e501aec9c91b9716e4c8c3429a4dc1e615c133c4c9378335",
    ),
)

# "Big LaMa" (Apache 2.0), used only by the "AI" hypothesis
LAMA = Weight(
    "big-lama.pt",
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
    "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
)


def weights_dir() -> Path:
    import torch

    return Path(torch.hub.get_dir()) / "checkpoints"


def weights_present() -> bool:
    """Quick check before an analysis, so that it never starts a download."""
    return all((weights_dir() / w.file_name).is_file() for w in WEIGHTS)


def lama_ready() -> bool:
    """Whether the "AI" hypothesis can run: PyTorch is installed and the weights are in place."""
    if find_spec("torch") is None:
        return False
    return (weights_dir() / LAMA.file_name).is_file()


def is_intact(weight: Weight) -> bool:
    path = weights_dir() / weight.file_name
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == weight.sha256
