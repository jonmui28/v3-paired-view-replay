"""Fit with no digit labels. Only validation aggregates go to the adaptive planner."""
import sys
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

TRAIN = 54000
TEST = 60000
CONDITIONS = ("quiet", "noisy")


def scale(x):
    centered = x - x[:TRAIN].mean(0)
    return centered / np.sqrt(np.mean(np.sum(centered[:TRAIN] ** 2, axis=1)))


def encode(images, encoding, seed):
    x = images.astype(np.float32) / 255
    if encoding == "gradient":
        tiles = x.reshape(-1, 28, 28)
        dx = np.diff(tiles, axis=2, prepend=0.)
        dy = np.diff(tiles, axis=1, prepend=0.)
        x = np.hstack([x, dx.reshape(len(x), -1), dy.reshape(len(x), -1)]).astype('float32')
    dims = 64 if encoding == "wide" else 32
    model = PCA(n_components=dims, svd_solver="randomized", random_state=seed,
                n_oversamples=10, iterated_power=4, whiten=encoding == "white").fit(x[:TRAIN])
    z = model.transform(x).astype(float)
    if encoding == "spherical":
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    return scale(z)


def canonical(x, y):
    def inverse_root(z):
        eig, vec = np.linalg.eigh(z.T @ z / TRAIN)
        return (vec / np.sqrt(eig + .001)) @ vec.T

    left = inverse_root(x[:TRAIN])
    right = inverse_root(y[:TRAIN])
    cov = left @ (x[:TRAIN].T @ y[:TRAIN] / TRAIN) @ right
    u, s, v = np.linalg.svd(cov, full_matrices=False)
    return scale(x @ left @ u[:, :6] * s[:6]), scale(y @ right @ v[:6].T * s[:6])


def experiment(x, y, spec, seed, shuffle, final):
    order = shuffle if shuffle is not None else np.arange(TRAIN)
    if spec["trace"] == "smooth":
        y = y.reshape(len(y), 5, 4).mean(2)
    y = scale(y.astype(float))
    if spec["fusion"] == "canonical":
        x, y = canonical(x, np.vstack([y[order], y[TRAIN:]]))
        order = np.arange(TRAIN)
    weight = spec["trace_weight"]
    train = np.hstack([x[:TRAIN], y[order] * weight]) / np.sqrt(1 + weight**2)
    fit = KMeans(n_clusters=10, n_init=1, max_iter=100, algorithm="lloyd",
                 random_state=seed).fit(train)
    centers = fit.cluster_centers_ * np.sqrt(1 + weight**2)
    rows = slice(TEST, None) if final else slice(TRAIN, TEST)
    dim = x.shape[1]
    a = cdist(x[rows], centers[:, :dim], "sqeuclidean")
    b = cdist(y[rows], centers[:, dim:] / weight, "sqeuclidean")
    joint = (a + b * weight**2) / (1 + weight**2)
    groups = np.array([d.argmin(1) for d in (joint, a, b)], dtype=np.uint8)
    return groups, int(fit.n_iter_)


def validate(paired, broken):
    agreement = []
    stability = []
    for i, data in enumerate(paired):
        agreement.append(float(np.mean(data[1] == data[2])))
        for old in paired[:i]:
            stability.extend(adjusted_rand_score(a, b) for a, b in zip(data, old))
    placebo = np.mean([np.mean(p[1] == p[2]) for p in broken])
    return dict(agreement=float(np.mean(agreement)), shuffled=float(placebo),
                stability=float(np.mean(stability)),
                groups=int(min(len(np.unique(p[0])) for p in paired)))


def run():
    final = sys.argv[1] == "final"
    configs = json.loads(Path("configs.json").read_text())
    data = np.load("views.npz", allow_pickle=False)
    assert set(data.files) == {"images", *CONDITIONS}
    assert len(data["images"]) == (70000 if final else TEST)
    results = {}
    iterations = {}
    for seed in range(10 if final else 4):
        rng = np.random.default_rng(10000 + seed)
        order = rng.permutation(TRAIN)
        while np.any(order == np.arange(TRAIN)):
            order = rng.permutation(TRAIN)
        for mode in sorted({spec["image"] for spec in configs.values()}):
            x = encode(data["images"], mode, seed)
            for name, spec in configs.items():
                if spec["image"] != mode:
                    continue
                for tag in CONDITIONS:
                    key = name + "_" + tag
                    for suffix, idx in ([("", None)] if final else [("", None), ("_broken", order)]):
                        pred, steps = experiment(x, data[tag], spec, seed, idx, final)
                        results.setdefault(key + suffix, []).append(pred)
                        iterations.setdefault(key + suffix, []).append(steps)
    if final:
        np.savez_compressed("locked.npz", **results)
    else:
        results = {key: validate(values, results[key + "_broken"])
                   for key, values in results.items() if not key.endswith("_broken")}
        Path("validation.json").write_text(json.dumps(results, allow_nan=False, indent=2))
    Path("iterations.json").write_text(json.dumps(iterations, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
