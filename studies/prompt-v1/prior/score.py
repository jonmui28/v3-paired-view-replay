"""Run after prediction lock; independently align each 10-group test partition."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

home = Path(__file__).resolve().parent
root = home.parent
raw = gzip.decompress(Path(sys.argv[1]).read_bytes())
truth = np.frombuffer(raw, dtype=np.uint8, offset=8).astype(int)
assert truth.shape == (10000,)
truth = truth[np.random.default_rng(3294).permutation(10000)]
original = json.loads((root / 'scores.json').read_bytes())
metrics = {}


def grade(key, matrix):
    assert matrix.shape == (10, 10000) and matrix.min() >= 0 and matrix.max() < 10
    values = []
    for groups in matrix:
        contingency = np.bincount(truth * 10 + groups, minlength=100).reshape(10, 10)
        values.append(float(contingency[linear_sum_assignment(-contingency)].sum() / len(truth)))
    if key in original:
        np.testing.assert_allclose(values, original[key]['restarts'], atol=1.e-12, rtol=0)
    metrics[key] = dict(mean=float(np.mean(values)), restarts=values)


with np.load(home/'control.npz', allow_pickle=False) as controls, np.load(root/'locked.npz', allow_pickle=False) as stored:
    for tag in ["quiet", "noisy"]:
        for key in ["raw", "slope", "cca"]:
            grade(tag+"_"+key, controls[tag+"_"+key])
        for arm in ["baseline", "open", "alternative", "explanation"]:
            for idx, view in enumerate(["joint", "image", "trace"]):
                grade(f"{arm}_{tag}_{view}", stored[arm+"_"+tag][:,idx])
for key in list(metrics):
    if not key.startswith("quiet_") and "_quiet_" not in key:
        continue
    b = key.replace("quiet", "noisy")
    a = np.asarray(metrics[key]["restarts"])
    pair = (a + np.asarray(metrics[b]["restarts"])) / 2
    metrics[key.replace("quiet_", "")] = dict(mean=float(pair.mean()), restarts=pair.tolist())
(home/'grades.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
