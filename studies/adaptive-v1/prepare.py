"""Coordinator-only generation after locking the selected design."""
from pathlib import Path
import json
import numpy as np


def prepare(archive, target):
    target.mkdir(exist_ok=True, parents=True)
    with np.load(archive / "views.npz") as src, np.load(archive / "grading.npz") as sealed:
        y = sealed["y"]
        assert len(y) == len(src["images"]) == 70000
        arrays = dict(images=src["images"])
        rng = np.random.default_rng(883107)
        for key, sigma in (("quiet", 0.1), ("noisy", np.sqrt(.5))):
            values = src[key].copy()
            eps = rng.standard_normal((10000, 20))
            values[60000:] = y[60000:, None] * np.linspace(0, 1, 20) + sigma * eps
            arrays[key] = values
        np.savez_compressed(target / "views.npz", **arrays)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    assert (root / "selection.json").is_file()
    prepare(root / "coordinator", root / "fresh")
