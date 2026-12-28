"""Run python audit.py /path/to/t10k-labels-idx1-ubyte.gz in this directory."""
from pathlib import Path
import gzip
import hashlib
import sys
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from grade import score, sha
from reference import compare

def read(path):
    return json.loads(Path(path).read_bytes())

def audit(labels):
    raw = Path(labels).read_bytes()
    assert hashlib.md5(raw).hexdigest() == 'ec29112dd5afa0611ce80d1b7f02629c'
    y = np.frombuffer(gzip.decompress(raw), dtype=np.uint8, offset=8)
    y = y[np.random.default_rng(3294).permutation(10000)]
    lock = read('prediction-lock.json')
    assert sha('solve.py') == lock['worker']
    assert sha('grade_before_fix.py') == lock['grader']
    assert sha('grade.py') == read('grading-fix.json')['corrected']
    scores = read('scores.json')
    batches = {}
    checked = 0
    for seed in range(10):
        path = f'pred{seed}.npz'
        assert sha(path) == lock['files'][path]
        with np.load(path, allow_pickle=False) as data:
            for key, a in data.items():
                assert a.shape == (10000,) and np.all(np.isfinite(a))
                batches.setdefault(key, []).append(a)
                if key.endswith(('_sse', '_tss')):
                    assert a.min() >= 0
                    continue
                assert a.dtype == np.uint8 and a.max() < 10
                counts = np.zeros((10, 10), dtype=int)
                np.add.at(counts, (a, y), 1)
                idx = linear_sum_assignment(10000 - counts)
                assert counts[idx].sum() / len(y) == scores[key]['restarts'][seed]
                checked += 1
    values = score(dict(truth=y, **{k: np.stack(v) for k, v in batches.items()}))
    assert values.keys() == scores.keys()
    for k, arr in values.items():
        np.testing.assert_allclose(arr, scores[k]['restarts'], atol=1e-10, rtol=0)
        np.testing.assert_allclose(arr.mean(), scores[k]['mean'], atol=1e-10, rtol=0)
    assert compare(scores) == read('comparison.json')
    print(checked, 'independently matched assignments,', len(values), 'metrics verified')

if __name__ == '__main__':
    audit(sys.argv[1])
