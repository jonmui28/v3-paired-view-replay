from pathlib import Path

import numpy as np


def make(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(archive / "views.npz") as data, np.load(archive / "grading.npz") as truth:
        rng = np.random.default_rng(173904)
        views = dict(images=data["images"])
        for tag, sigma in (("quiet", .1), ("noisy", np.sqrt(.5))):
            channel = data[tag].copy()
            draws = rng.normal(size=(10000, 20))
            channel[60000:] = truth["y"][60000:, None] * np.linspace(0, 1, 20) + sigma * draws
            views[tag] = channel
        np.savez_compressed(destination / "views.npz", **views)


if __name__ == "__main__":
    make(Path("coordinator"), Path("final"))
