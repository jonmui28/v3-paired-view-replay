"""Recover coordinates and prototypes, then run the separately labeled dimension sweep."""
import hashlib
from threadpoolctl import threadpool_limits
import numpy as np
import json
from pathlib import Path


def component_projection(train, test, center, count):
    # The columns are centred on the training mean. Fix signs for reproducibility.
    mu = train.mean(axis=0)
    _, vec = np.linalg.eigh(train.T @ train / len(train) - np.outer(mu, mu))
    vec = vec[:, -count:][:, ::-1].copy()
    vec *= np.where(vec[np.abs(vec).argmax(0), np.arange(count)] < 0, -1., 1.)
    return (train - mu) @ vec, (test - mu) @ vec, (center - mu) @ vec


def collect():
    source = Path("predict.py").read_text(encoding="utf-8")
    assert source.count("        assigned = fit.predict(truth)")==1
    instrument = source.replace("        assigned = fit.predict(truth)",
                                "        assigned = fit.predict(truth)\n        export(train, x, y, weight, fit, assigned, raw, groups)")
    env = {"__name__": "capture", "export": capture}
    exec(compile(instrument, "predict.py", "exec"), env)
    data = np.load("views.npz", allow_pickle=False)
    model = json.loads(Path("selection.json").read_text())["models"]
    saved = np.load("locked.npz", allow_pickle=False)
    rng = np.random.default_rng(10000)
    order = rng.permutation(54000)
    while np.any(order == np.arange(54000)):
        order = rng.permutation(54000)
    for mode in sorted({cfg['image'] for cfg in model.values()}):
        x = env["encode"](data["images"], mode, 0)
        for arm, cfg in model.items():
            if cfg["image"] != mode:
                continue
            for noise in (["quiet", "noisy"] if arm == "alternative" else ["quiet"]):
                name = arm + "_" + noise
                context.update(name=name, images=data["images"])
                pred, _ = env["experiment"](x, data[noise], cfg, 0, None, True)
                assert np.array_equal(pred, saved[name][0]), name
    np.savez_compressed("geometry.npz", **result)


def capture(train, x, y, weight, fit, assigned, raw, groups):
    name = context["name"]
    test = np.hstack((x[60000:], y[60000:] * weight)) / np.sqrt(1 + weight**2)
    projected, points, centers = component_projection(train, test, fit.cluster_centers_, 4)
    result[name + "_pc"] = points.astype(np.float32)
    result[name + "_centers"] = centers
    result[name + "_train"] = assigned.astype(np.uint8)
    if name.startswith("alternative_"):
        result[name + "_templates"] = np.stack([context["images"][:54000][assigned == k].mean(0)
                                               for k in range(10)]).astype(np.float32)
        result[name + "_traces"] = np.stack([raw[:54000][assigned == k].astype(float).mean(0)
                                            for k in range(10)])
    if name == "alternative_quiet":
        from sklearn.cluster import KMeans
        for dims in range(1, 5):
            preds = []
            for seed in range(10):
                kmeans = KMeans(n_clusters=10, n_init=4, random_state=seed,
                                max_iter=100, algorithm="lloyd").fit(projected[:, :dims])
                preds.append(kmeans.predict(points[:, :dims]))
            result["dim_" + str(dims)] = np.array(preds, dtype=np.uint8)


if __name__ == "__main__":
    context = {}
    result = {}
    with threadpool_limits(limits=1):
        collect()
