# Can paired measurements help when one instrument is missing?

**V3 found a measurable benefit for images but fell short of PIMA on joint accuracy.** The [Trask et al. preprint](https://arxiv.org/abs/2202.03242v1) has a synthetic MNIST experiment and a mechanical experiment. This replay covers the former. We could not verify the original 91 matched lattice images and compression curves. The result concerns clustering and transfer. It does not validate a materials discovery or reproduce the generative results.

## Comparison to [Table 1](https://arxiv.org/pdf/2202.03242#page=7)

| Noise | Inputs at test after paired training | V3 mean | V3 best | PIMA mean | PIMA best |
|---|---|---:|---:|---:|---:|
| quiet | both | 85.23% | 95.85% | 96.74% | 100.00% |
| quiet | image | 71.20% | 80.24% | — | 79.62% |
| quiet | trace | 91.35% | 100.00% | — | 99.98% |
| noisy | both | 88.60% | 95.08% | 93.15% | 98.53% |
| noisy | image | 74.86% | 80.08% | — | 84.85% |
| noisy | trace | 86.52% | 94.24% | — | 78.33% |

Both joint means use ten starts. The paper gives only maxima for missing inputs. For example, the higher-noise trace result looks favorable on the best run, but a comparison of averages is unavailable. V3 scored its own predictions against a reconstructed dataset. The PIMA values are published results, with a different tuning procedure and potentially different noise realizations, splits and cross-modal assignment conventions. The gaps are descriptive. No original PIMA model was rerun.

## What the experiment established

* Training on correctly paired observations raised mean image-only clustering from 55.24% to 71.20% at low noise and 74.86% at high noise. The paired improvements were 15.96 and 19.62 percentage points. Pointwise 95% intervals were [11.41, 20.66] and [16.02, 23.01] points.
* The average of the six settings fell from 82.96% to 62.09% after deliberately breaking training pairs. The matched difference was 20.88 points [17.21, 24.63]. This is a V3 control metric. The paper reports no equivalent aggregate.
* A trace-only model trained independently reached 100% and 89.62%, above the joint means in both conditions. Training on both views can hurt a strong channel. The synthetic trace encodes the digit in its slope. Independent physical measurements could behave differently.
* The estimates use 2,000 paired resamples over test records and restart indices with one fixed training split. The intervals omit variability across training datasets. Nine of 130 fits reached the 100-iteration limit. All were retained. Optimal matching uses test labels to name clusters separately in each setting. Accuracy of a fixed, independently calibrated classifier remains open.

## Who saw what

The coordinator knew the target, prepared the measurements, translated the reviewed plan into numerical code and held the answer key. V3 received [the task and constraints](agents/agent-request.json), including dimensions, group count, noise conditions, scoring rules, a missing-input requirement, single-input controls and a pairing test. The solver and design roles had no target title, method, trace equation or paper scores. After prediction lock, the interpretation roles received the data provenance and measured scores. The coordinator compared against the paper separately.

V3 issued [five searches](agents/broker.json) against a coordinator-curated index of historical abstracts. Of 66 candidate titles, 14 were indexed, eight first-version abstracts were admitted and six cited. The cutoff was February 6, 2022, the day before the first public preprint. Direct web access was disabled. [The audit ledger](agents/document-index.json) includes exclusion metadata for the coordinator. The ledger itself was withheld from research roles. The restricted search and packet record cannot rule out prior model knowledge.

V3 chose PCA on images (32 components), per-view scaling, equal weighting, ten-cluster k-means, projected centroids for missing measurements, and ridge regression to probe transfer. PIMA used a learned representation with an explicit physical model for the trace. See the [reviewed design](agents/design.json), [analyst revision](agents/run-2-analysis.json), [review](agents/run-2-review.json) and [stopping decision](agents/run-decision.json). The reviewer requested a comparison with the paired mapping held fixed. The analyst revised the interpretation before acceptance. Five conditions cover the image baseline, two main noise settings and two sensitivity settings. These were one fixed design with ten restarts, without iterative test-set tuning.

## Verify or rerun

Use Linux with NumPy, SciPy, scikit-learn and threadpoolctl. [Worker receipts](job-hashes.json) record package versions, timings and iterations. The factory revision was fecfed288f17c1de971ef620ec58b005bdfc2091. The agents directory stores the role records. The coordinator's scripts and the full repository include the answer and must be withheld from future blinded agents.

1. Download [the test labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz) from the public MNIST mirror. Run `python audit.py t10k-labels-idx1-ubyte.gz` here. It checks the locked predictions, reconstructs cluster assignments independently and verifies the score summaries and [comparison](comparison.json).
2. To regenerate measurements, also download the three other compressed files named in [coordinator_data.py](coordinator_data.py) from that directory. Run `python coordinator_data.py`. The 54,000/6,000/10,000 split is fixed. The coordinator used the digit times a 20-point grid from zero to one plus Gaussian noise. We read 0.01 and 0.5 as variances. Using them as standard deviations instead gave 80.62% across the six settings. The sensitivity run shares standardized noise with its main counterpart.
3. Give each seed from 0 through 9 an isolated working directory containing only solve.py and coordinator/views.npz. Run `python solve.py SEED` there. Compare assignments.npz with the corresponding predN.npz. Library and hardware variation may change exact hashes. Keep new results in a separate directory with their own lock.
4. For the archived run, copy coordinator/grading.npz here and run `python grade.py` to regenerate the full bootstrap. [Scores](scores.json) include per-restart outcomes. The plan and hashes document local ordering, without an external preregistration timestamp. Two dry-run array errors were corrected before predictions. The [grading repair](grading-fix.json) moved the label-vector shape check after prediction lock. The original grader is archived.

The original source data and fitted transforms are excluded. The prediction archives contain group assignments and per-example residual sums for the transfer analysis.

## Follow-up study

[Five-round adaptive representation study](studies/adaptive-v1/STUDY.md) with a separate protocol, decision history and evaluation.

[Three-instruction study](studies/prompt-v1/STUDY.md) on open exploration, PCA alternatives and scientific explanations.

[MNIST plots for comparison with PIMA Figures 2–5](studies/prompt-v1/figures/README.md) · [PDF](studies/prompt-v1/figures/MNIST-comparison.pdf)

[Before PIMA: the six cited papers and new controls on the same observations](studies/prompt-v1/prior/REPORT.md)
