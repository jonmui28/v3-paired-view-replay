"""Verify locked predictions before matching groups separately within each condition."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(root, truth):
    for name, digest in json.loads((root / 'prediction-lock.json').read_bytes()).items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    target = np.load(truth)["y"][60000:].astype(int)
    assert target.shape == (10000,)
    scores = {}
    with np.load(root / "locked.npz", allow_pickle=False) as ar:
        for key, predictions in ar.items():
            assert predictions.dtype == np.uint8 and predictions.shape == (10, 3, 10000)
            assert predictions.max() < 10
            for i, view in enumerate(("joint", "image", "trace")):
                values = []
                for p in predictions[:, i]:
                    counts = np.bincount(10 * target + p, minlength=100).reshape(10, 10)
                    values.append(float(counts[linear_sum_assignment(-counts)].sum()) / 10000)
                scores[key + "_" + view] = values
    designs = ("baseline", "open", "alternative", "explanation")
    for arm in designs:
        for view in ("joint", "image", "trace"):
            scores[arm + "_" + view] = np.mean(
                [scores[arm + "_" + tag + "_" + view] for tag in ("quiet", "noisy")], axis=0
            ).tolist()
    for arm in designs[1:]:
        for other in designs[:designs.index(arm)]:
            for field in ("joint", "image", "trace", "quiet_joint", "noisy_joint"):
                scores[f"{arm}_vs_{other}_{field}"] = (np.array(scores[arm + "_" + field])
                                                      - scores[other + "_" + field]).tolist()
    idx = np.random.default_rng(77104).integers(10, size=(10000, 10))
    return {key: dict(mean=float(np.mean(x)), restarts=x,
                      restart_interval=np.percentile(np.array(x)[idx].mean(1), [2.5, 97.5]).tolist())
            for key, x in scores.items()}


if __name__ == "__main__":
    home = Path(__file__).resolve().parent
    report = evaluate(home, home / "coordinator/grading.npz")
    (home / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
