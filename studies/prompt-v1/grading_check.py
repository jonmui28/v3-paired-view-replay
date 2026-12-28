"""Check assignments via a second contingency construction without regenerating signals."""
from pathlib import Path
import gzip
import json
import hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment


def verify(home, labels):
    raw = labels.read_bytes()
    assert hashlib.md5(raw).hexdigest() == 'ec29112dd5afa0611ce80d1b7f02629c'
    y = np.frombuffer(gzip.decompress(raw), np.uint8, offset=8)
    y = y[np.random.default_rng(3294).permutation(10000)]
    report = json.loads((home / "scores.json").read_bytes())
    for f, expected in json.loads((home / "prediction-lock.json").read_bytes()).items():
        assert hashlib.sha256((home / f).read_bytes()).hexdigest() == expected
    checked = 0
    with np.load(home / "locked.npz") as predictions:
        for tag, data in predictions.items():
            for view, kind in enumerate(["joint", "image", "trace"]):
                for i, row in enumerate(data[:, view]):
                    counts = np.zeros((10, 10), dtype=int)
                    np.add.at(counts, (row, y), 1)
                    metric = counts[linear_sum_assignment(counts, maximize=True)].sum() / len(y)
                    assert metric == report[tag + "_" + kind]["restarts"][i]
                    checked += 1
    for item in report.values():
        assert abs(item["mean"] - sum(item["restarts"]) / 10) < 1e-12
    print(checked, "independently verified scores")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent, Path(__import__("sys").argv[1]))
