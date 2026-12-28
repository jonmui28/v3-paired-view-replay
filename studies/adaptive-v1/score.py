"""Grade locked predictions and estimate variability across paired restarts."""
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def grade(folder, truth_file):
    lock = json.loads((folder / "prediction-lock.json").read_bytes())
    for file, digest in lock.items():
        assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == digest
    labels = np.load(truth_file)["y"][60000:].astype(int)
    assert labels.shape == (10000,)
    table = {}
    with np.load(folder / "rounds/6/locked.npz", allow_pickle=False) as data:
        for key, groups in data.items():
            assert groups.shape == (10, 3, 10000)
            assert groups.dtype == np.uint8 and groups.max() < 10
            for j, view in enumerate(["joint", "image", "trace"]):
                values = []
                for pred in groups[:, j]:
                    c = np.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
                    values.append(float(c[linear_sum_assignment(-c)].sum()) / len(labels))
                table[key + "_" + view] = values
    reports = {}
    for arm in ("base", "winner"):
        for view in ("joint", "image", "trace"):
            table[arm + "_" + view] = np.mean(
                [table[arm + "_" + tag + "_" + view] for tag in ("quiet", "noisy")], axis=0
            ).tolist()
        table[arm + "_all"] = np.mean([table[arm + "_" + view]
                                        for view in ("joint", "image", "trace")], axis=0).tolist()
    for key in list(table):
        if key.startswith("winner_"):
            field = key.removeprefix("winner_")
            table["change_" + field] = (np.array(table[key]) - table["base_" + field]).tolist()
    draw = np.random.default_rng(904).integers(10, size=(10000, 10))
    for key, values in table.items():
        means = np.array(values)[draw].mean(1)
        reports[key] = dict(mean=float(np.mean(values)), seeds=values,
                            restart_interval=np.percentile(means, [2.5, 97.5]).tolist())
    return reports


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    results = grade(root, root / "coordinator/grading.npz")
    (root / "scores.json").write_text(json.dumps(results, indent=2, allow_nan=False))
