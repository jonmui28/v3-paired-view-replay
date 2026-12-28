# Adaptive paired-view study

Can v3 use unlabeled evidence to choose a representation that improves joint digit clustering? The benchmark belongs to the same [paired-measurement study](../../README.md). The factory revision is [recorded here](registration.json). All five interventions use a fresh decision history. A previous trial with a different planner was interrupted before grading. Its decisions and measurements are excluded from the new history.

The [protocol](protocol.json) fixes the design catalog and selection rule. The [controller](controller.py) passes the complete validation history to the factory planner. The [worker](worker.py) runs each configuration on Locust. Round zero measures the baseline. Rounds one through five each allow one new design. The planner has no label feedback or web access. The controller selects the highest eligible score, retaining the incumbent on ties.

Development uses the original 54,000 training and 6,000 validation pairs. Final grading compares the locked selection and the original representation on ten matched restarts with fresh noise on previously evaluated images. This is a development replay. The primary endpoint is the difference in mean joint clustering accuracy across both conditions.

## Outcomes

| Endpoint | Baseline % | Selected % | Change in points [95% restart interval] |
|---|---:|---:|---:|
| Joint, lower noise | 85.28 | 94.33 | +9.05 [+2.42, +15.86] |
| Joint, higher noise | 88.65 | 90.36 | +1.71 [-3.87, +7.42] |
| Joint, primary | 86.97 | 92.34 | +5.38 [+0.72, +10.74] |
| Image only | 73.03 | 75.92 | +2.88 [-0.82, +7.21] |
| Trace only | 88.81 | 90.22 | +1.42 [-3.15, +6.49] |
| Six-cell average | 82.94 | 86.16 | +3.23 [-1.06, +8.08] |

The selected model normalized each image's 32 principal component scores to unit length and doubled the trace weight. The joint score rose by 5.38 percentage points. The higher-noise result is less certain. Intervals reflect 10,000 paired bootstrap resamples of ten restarts with fixed observations and noise. They omit sampling across new specimens, splits, planners and datasets. Matching optimizes the cluster-to-digit permutation separately for each test configuration. The trace slope encodes the digit, so increased trace weighting can exploit a property of this synthetic problem.

## Development history

| Step | Image / trace / trace weight / fusion | Validation score | Next choice or stop |
|---|---|---:|---|
| 0 | `pca / raw / 1.0 / concat` | 0.70991 | [Decision](rounds/0/decision.json) |
| 1 | `pca / raw / 1.0 / canonical` | 0.43711 | [Decision](rounds/1/decision.json) |
| 2 | `pca / smooth / 1.0 / concat` | 0.70688 | [Decision](rounds/2/decision.json) |
| 3 | `spherical / raw / 1.0 / concat` | 0.70590 | [Decision](rounds/3/decision.json) |
| 4 | `spherical / raw / 0.5 / concat` | 0.66806 | [Decision](rounds/4/decision.json) |
| 5 | `spherical / raw / 2.0 / concat` | 0.76350 | [Decision](rounds/5/decision.json) |

The planner selected a different experiment after observing the failure of canonical fusion. Smoothing and unit length alone did not displace the baseline. Halving the trace weight after image normalization lowered agreement above the shuffled control. The next proposal tested the opposite direction with the same image encoding. It was the first candidate to improve the prespecified score. This is evidence of adaptation within one run. Attribution to a specific model upgrade or to adaptation versus a fixed search needs a separate control.

## Audit and replay

The [selection record](selection.json) contains the successive predictions, falsifiers, development measurements and incumbent. [Selection hashes](selection-lock.json) precede final computation, and the [prediction lock](prediction-lock.json) precedes grading. Final outputs include cluster assignments. Each job records iteration counts. The original worker outputs are checked by SHA-256. Development receipts use the original split, then [prepare.py](prepare.py) changes only the noise for the test records.

To verify the scores using Python, NumPy and SciPy, place the original four MNIST archives listed in [the data generator](../../coordinator_data.py) at the repository root. Run `python coordinator_data.py` at the root. Copy coordinator/grading.npz into a coordinator subdirectory of this study and run `python score.py` from here. The archived assignments suffice for checking all scores. For a full numerical replay also copy coordinator/views.npz into that subdirectory, then run `python prepare.py`. Run worker.py in separate Linux directories with views.npz and configs.json. Use the config field in each receipt. Development uses the first 60,000 rows, argument dev, and final scoring uses fresh/views.npz, argument final. Package dependencies include scikit-learn and threadpoolctl. Keep labels in the grading directory only.

The reviewed interpretation is archived under [interpretation](interpretation/). This study used the original benchmark problem constraints. The adaptive agents received no target-paper scores or methods. Direct search was disabled. The prior run's test metrics were already available to the coordinator.
