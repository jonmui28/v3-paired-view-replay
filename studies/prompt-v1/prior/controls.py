"""Retrospective controls for the paired-view experiment. Worker accepts inputs without labels."""
from pathlib import Path
import json
import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh, svd
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

TRAIN = 54000
TEST = 60000


def centered(x):
    return x - x[:TRAIN].mean(axis=0)


def scale(x):
    z = centered(x)
    return z / np.sqrt(np.mean(np.sum(z[:TRAIN] ** 2, axis=1)))


def cca_image(x, trace):
    """Linear regularized CCA trained on the original paired observations."""
    def invroot(z):
        w, u = eigh(z.T @ z / TRAIN)
        return (u / np.sqrt(np.maximum(w, 0.) + 1e-4)) @ u.T

    x, y = centered(x), centered(trace)
    a, b = invroot(x[:TRAIN]), invroot(y[:TRAIN])
    cov = a @ (x[:TRAIN].T @ y[:TRAIN] / TRAIN) @ b
    u, r, _ = svd(cov, full_matrices=False)
    test_image = x[TEST:] @ (a @ u[:, :10])
    graph = kneighbors_graph(test_image, n_neighbors=10, mode="connectivity", include_self=False)
    graph = graph.maximum(graph.T)
    assert graph.diagonal().sum() == 0
    degree = np.asarray(graph.sum(1)).ravel()
    invroot = diags(1 / np.sqrt(degree))
    vals, vec = eigsh(invroot @ graph @ invroot, k=10, which="LA",
                      v0=np.random.default_rng(156).normal(size=len(degree)), tol=1e-7)
    features = vec / np.maximum(1e-14, np.linalg.norm(vec, axis=1, keepdims=True))
    assignments = []
    for seed in range(10):
        groups = KMeans(n_clusters=10, n_init=20, init="random", max_iter=300,
                        random_state=seed, algorithm="lloyd").fit_predict(features)
        assignments.append(groups)
    return np.array(assignments, dtype=np.uint8), dict(components=int(connected_components(graph)[0]),
                                                      correlations=r[:10].tolist())


def kmeans(x):
    x = np.ascontiguousarray(scale(x), dtype=np.float64)
    preds = []
    for seed in range(10):
        fit = KMeans(n_clusters=10, n_init=4, max_iter=100, algorithm="lloyd",
                     random_state=seed).fit(x[:TRAIN])
        preds.append(fit.predict(x[TEST:]))
    return np.asarray(preds, dtype=np.uint8)


def run():
    data = np.load("views.npz", allow_pickle=False)
    assert set(data.files) == {"images", "quiet", "noisy"}
    x = data["images"].reshape(70000, 784).astype(float) / 255.
    t = np.linspace(0, 1, 20)
    output = {}
    info = dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
    for tag in ["quiet", "noisy"]:
        y = data[tag].astype(float)
        assert y.shape == (70000,20)
        output[tag + "_raw"] = kmeans(y)
        output[tag + "_slope"] = kmeans(y @ t[:, None] / (t @ t))
        output[tag + "_cca"], info[tag] = cca_image(x, y)
    np.savez_compressed("control.npz", **output)
    Path("fit.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
