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


def original_encode(images, encoding, seed):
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


def encode(images, encoding, seed):
    if encoding in ("pca", "spherical", "wide", "white", "gradient"):
        return original_encode(images, encoding, seed)
    x = images.astype(np.float32) / 255
    tiles = x.reshape(-1, 28, 28)
    if encoding == "hog":
        vectors = []
        for start in range(0, len(x), 2000):
            chunk = tiles[start:start+2000]
            dy, dx = np.gradient(chunk, axis=(1, 2))
            bins = (np.arctan2(dy, dx) * (8 / np.pi)).astype(float) % 8
            bins = bins.astype(int) % 8
            norm = np.hypot(dy, dx)
            h = np.stack([(norm * (bins == i)).reshape(-1, 4, 7, 4, 7).sum((2, 4))
                          for i in range(8)], axis=-1)
            blocks = np.concatenate([h[:, i:i+3, j:j+3] for i in (0, 1) for j in (0, 1)], axis=-1)
            blocks /= np.maximum(np.linalg.norm(blocks, axis=-1, keepdims=True), 1e-8)
            vectors.append(blocks.reshape(len(chunk), -1))
        z = np.vstack(vectors)
    elif encoding == "pool":
        z = tiles.reshape(len(x), 14, 2, 14, 2).mean((2, 4)).reshape(len(x), -1)
    elif encoding == "edges":
        pooled = tiles.reshape(len(x), 14, 2, 14, 2).mean((2, 4))
        z = np.hstack([np.diff(pooled, axis=i).reshape(len(x), -1) for i in (1, 2)])
    elif encoding in ("random", "rbf"):
        rng = np.random.default_rng(seed)
        z = x @ rng.standard_normal((784, 96), dtype=np.float32)
        if encoding == "rbf":
            z = np.cos(z / 7 + rng.uniform(0, 2 * np.pi, 96))
    elif encoding == "mlp":
        from sklearn.neural_network import MLPRegressor
        model = MLPRegressor(hidden_layer_sizes=(64,), activation="relu", max_iter=6,
                             random_state=seed, batch_size=256).fit(x[:TRAIN], x[:TRAIN])
        z = np.maximum(x @ model.coefs_[0] + model.intercepts_[0], 0)
    elif encoding == "unit":
        centered = x - x[:TRAIN].mean(0)
        z = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    elif encoding == "pixels":
        z = x
    else:
        raise ValueError(encoding)
    return scale(z.astype(float))


def features(y, spec):
    mode = spec["trace"]
    if mode == "raw":
        return y
    if mode == "smooth":
        return y.reshape(len(y), 5, 4).mean(2)
    if mode == "unit":
        return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8)
    if mode == "mean":
        return y.mean(1, keepdims=True)
    if mode == "magnitude":
        return np.linalg.norm(y, axis=1, keepdims=True)
    if mode == "diff":
        return np.diff(y, axis=1)
    if mode == "fft":
        return np.abs(np.fft.rfft(y, axis=1))
    if mode == "bins":
        return y[:, ::2]
    if mode == "moments":
        return np.column_stack([y.mean(1), y.std(1), y.min(1), y.max(1)])
    t = np.linspace(0, 1, y.shape[1])
    if mode == "basis":
        vec = t ** spec["power"]
        return (y @ vec[:, None]) / (vec @ vec)
    if mode in ("line", "quadratic"):
        degree = 1 if mode == "line" else 2
        return y @ np.linalg.pinv(np.vander(t, degree + 1, increasing=True)).T
    raise ValueError(mode)


def experiment(x, raw, spec, seed, shuffle, final):
    order = shuffle if shuffle is not None else np.arange(TRAIN)
    y = scale(features(raw.astype(float), spec))
    if spec["fusion"] != "concat":
        y = np.vstack([y[order], y[TRAIN:]])
        if spec["fusion"] == "canonical":
            x, y = canonical(x, y)
        else:
            gram = x[:TRAIN].T @ x[:TRAIN] / TRAIN
            w = np.linalg.solve(gram + .001 * np.eye(x.shape[1]), x[:TRAIN].T @ y[:TRAIN] / TRAIN)
            x = scale(x @ w)
        order = np.arange(TRAIN)
    weight = spec["weight"]
    train = np.hstack([x[:TRAIN], y[order] * weight]) / np.sqrt(1 + weight**2)
    mode = spec["solver"]
    dim = x.shape[1]
    if mode == "diagonal":
        from sklearn.mixture import GaussianMixture
        fit = GaussianMixture(n_components=10, covariance_type="diag", max_iter=50, reg_covar=1e-5,
                              random_state=seed).fit(train)
        centers = fit.means_
    else:
        start = "k-means++"
        if mode == "shared":
            labels = KMeans(10, n_init=1, max_iter=100, random_state=seed).fit_predict(y[order])
            start = np.array([train[labels == k].mean(0) for k in range(10)])
        fit = KMeans(n_clusters=10, n_init=4 if mode == "multi" else 1, max_iter=100,
                     algorithm="lloyd", init=start, random_state=seed).fit(train)
        centers = fit.cluster_centers_
    rows = slice(TEST, None) if final else slice(TRAIN, TEST)
    if mode == "diagonal":
        def cost(z, columns):
            mu = centers[:, columns]
            var = fit.covariances_[:, columns]
            return (z*z @ (1/var).T - 2*z @ (mu/var).T +
                    (np.log(var) + mu**2/var).sum(1)) / 2
        factor = np.sqrt(1 + weight**2)
        a = cost(x[rows] / factor, slice(None, dim))
        b = cost(y[rows] * weight / factor, slice(dim, None))
        prior = np.log(np.maximum(fit.weights_, 1e-15))
        distances = [a + b - prior, a - prior, b - prior]
    else:
        centers = centers * np.sqrt(1 + weight**2)
        a = cdist(x[rows], centers[:, :dim], "sqeuclidean")
        b = cdist(y[rows], centers[:, dim:] / weight, "sqeuclidean")
        distances = [(a + b * weight**2) / (1 + weight**2), a, b]
    groups = np.array([d.argmin(1) for d in distances], dtype=np.uint8)
    if final:
        # Coordinator-only diagnostic using no test suffix during prediction.
        # Fit a mean trace per training cluster, and choose it from the prefix.
        truth = train[:TRAIN]
        assigned = fit.predict(truth)
        sums = np.zeros((10, raw.shape[1]))
        np.add.at(sums, assigned, raw[:TRAIN])
        counts = np.bincount(assigned, minlength=10)
        assert counts.min() > 0
        prototypes = sums / counts[:, None]
        prefix = raw[TEST:, :10].astype(float)
        suffix = raw[TEST:, 10:].astype(float)
        mid = cdist(prefix, prototypes[:, :10]).argmin(1)
        pred = prototypes[mid, 10:]
        default = raw[:TRAIN, 10:].astype(float).mean(axis=0)
        error = np.mean((pred - suffix)**2)
        reference = np.mean((default - suffix)**2)
        quality = dict(mse=float(error), training_mean_mse=float(reference),
                       skill=float(1-error/reference))
        return groups, quality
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
