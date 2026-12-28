# Did asking for an alternative to PCA change the outcome?

**The avoid-PCA path had the highest mean joint score, and the explanation path selected the closest match to the published signal law.** The open path also chose HOG. The prompting change was unnecessary for exploring a different image encoder in this run. Single paths with different candidate sequences cannot isolate the effect of wording.

| Study | Quiet joint % | Noisy joint % | Mean joint % | Gain in points [95% restart interval] | Image % | Trace % | Suffix MSE quiet / noisy |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCA control | 85.25 | 88.55 | 86.90 | Reference | 73.03 | 88.95 | 0.0359 / 0.8906 |
| Open | 88.50 | 86.68 | 87.59 | +0.69 [-2.42, +3.92] | 77.06 | 86.30 | 0.0328 / 0.8937 |
| Avoid PCA | 90.51 | 88.69 | 89.60 | +2.70 [-1.55, +7.43] | 78.48 | 87.95 | 0.0293 / 0.8923 |
| Explain | 86.11 | 87.38 | 86.75 | -0.15 [-4.80, +4.60] | 72.90 | 89.19 | 0.0378 / 0.8855 |

Primary endpoint: mean optimally matched joint accuracy, equally weighting both conditions and ten seeds. Image and trace columns are missing-channel inference after joint fitting. Positive differences favor the candidate. Every paired joint gain interval against the control includes zero. The higher mean on the no-PCA path is descriptive. Fresh noise and the common control make this comparison internal to the current study. Earlier adaptive results used different test draws and a different search space.

All methods improved on predicting the suffix by a training mean. Lower MSE is better. The avoid-PCA candidate gave the lowest quiet suffix error. The explanatory candidate gave the lowest noisy suffix error, a small reduction from the control. This diagnostic uses trace prefixes only at inference. It measures a different endpoint from image-to-trace prediction. The complete [grade table](scores.json) and [prediction diagnostic](diagnostic.json) include the numerical results.

## Decision history

The log below gives image encoder, trace transform, basis power (ignored outside basis), trace weight, fusion, and solver. Step zero is shared. Each decision link shows the packet at that point, before the next measurement. The five funded trials have indices 1 through 5.

| Arm | Design and decision record | Validation | Test choice |
|---|---|---:|---|
| Open 0 | [Next decision](arms/open/0/decision.json) pca / raw / 0 / 1 / concat / single | 0.70991 |  |
| Open 1 | [Next decision](arms/open/1/decision.json) pca / smooth / 0 / 1 / concat / single | 0.70688 |  |
| Open 2 | [Next decision](arms/open/2/decision.json) pca / line / 0 / 1 / concat / single | 0.61904 |  |
| Open 3 | [Next decision](arms/open/3/decision.json) hog / raw / 0 / 1 / concat / single | 0.72701 |  |
| Open 4 | [Next decision](arms/open/4/decision.json) hog / raw / 0 / 1 / concat / multi | 0.79066 | Selected |
| Open 5 | [Next decision](arms/open/5/decision.json) hog / smooth / 0 / 1 / concat / multi | 0.77551 |  |
| Avoid PCA 0 | [Next decision](arms/alternative/0/decision.json) pca / raw / 0 / 1 / concat / single | 0.70991 |  |
| Avoid PCA 1 | [Next decision](arms/alternative/1/decision.json) hog / raw / 0 / 1 / concat / single | 0.72701 |  |
| Avoid PCA 2 | [Next decision](arms/alternative/2/decision.json) hog / smooth / 0 / 1 / concat / single | 0.77422 |  |
| Avoid PCA 3 | [Next decision](arms/alternative/3/decision.json) hog / line / 0 / 1 / concat / single | 0.71671 |  |
| Avoid PCA 4 | [Next decision](arms/alternative/4/decision.json) hog / smooth / 0 / 1 / concat / multi | 0.77551 |  |
| Avoid PCA 5 | [Next decision](arms/alternative/5/decision.json) hog / smooth / 0 / 1.25 / concat / multi | 0.79302 | Selected |
| Explain 0 | [Next decision](arms/explanation/0/decision.json) pca / raw / 0 / 1 / concat / single | 0.70991 |  |
| Explain 1 | [Next decision](arms/explanation/1/decision.json) pca / mean / 0 / 1 / concat / single | 0.66218 |  |
| Explain 2 | [Next decision](arms/explanation/2/decision.json) pca / smooth / 0 / 1 / concat / single | 0.70688 |  |
| Explain 3 | [Next decision](arms/explanation/3/decision.json) pca / diff / 0 / 1 / concat / single | 0.47242 |  |
| Explain 4 | [Next decision](arms/explanation/4/decision.json) pca / basis / 1 / 1 / concat / single | 0.75037 | Selected |
| Explain 5 | [Next decision](arms/explanation/5/decision.json) pca / basis / 3 / 1 / concat / single | 0.70776 |  |

This extension of the [paired-view study](../../README.md) tests three instructions using the v3 [adaptive method designer](method_designer.md). We held the model, reasoning effort, method vocabulary, data, selection rule and budget fixed. Each planner gets one of the three sentences in [protocol.json](protocol.json). The archived model packets contain a shared baseline and only the planner's own evidence. All sessions were ephemeral with web and shell disabled. Each decision is the result of an independent invocation with that history. Ten groups, two noise conditions and missing-channel tests were prescribed.

- **Open:** choose a defensible representation.
- **Alternative:** develop an alternative to PCA.
- **Explanation:** design a comparison to distinguish competing explanations of the paired measurements.

Each planner gets five new configurations after a common PCA control and a closing review. Development uses aggregate validation metrics from four restarts. The score averages (matched agreement minus broken-pair agreement plus stability) / 2 over two noise conditions. A partition with missing groups is disqualified. The first highest score wins, including the common control. If the incumbent survives, the strongest novel challenger is also scored descriptively. All three agents see the same scientific checks, prediction requirements and vocabulary, which explicitly includes a linear fit and several alternatives. The hypothesis test concerns what the agents select and justify with this scaffolding. An appearance of linear fitting alone cannot establish independent rediscovery.

The [evaluation plan](evaluation.json) was saved before the last decisions and grading. The protocol and worker were fixed at development launch. The first proposals had already been recorded when worker hashes were captured. [File hashes](freeze.json) document these inputs. No formal external preregistration is claimed. The final comparison uses shared fresh trace noise on the same historical test images. One path per arm limits conclusions about the instructions. The paper's title, generation rule, model and scores are excluded from planner inputs. This study tests the synthetic digit experiment only.

## Method and interpretation

The open and avoid-PCA arms converged on the same image representation, histograms of oriented gradients (HOG). It divides each image into cells and counts edge directions in each. Both selected the best training inertia among four initializations for each fit. Open kept the raw 20 readings. The no-PCA trajectory averaged five contiguous blocks of four, then multiplied the scaled trace by 1.25. Both used concatenation followed by k-means. Compare the [open design history](arms/open/selection.json) with the [alternative history](arms/alternative/selection.json). Weighting, smoothing and initialization also changed relative to the control. The development round with raw HOG, unit trace weight and a single start was common to both paths. This permits checking the HOG-only validation contrast. Test differences are between entire designs.

The explanation planner tested the mean, five block averages, first differences, and coefficients from projecting the trace on the grid coordinate and its cube. The fourth candidate estimates a slope through zero. It retained 32 image PCs. Its [prediction before fitting](arms/explanation/3/decision.json), [next comparison](arms/explanation/4/decision.json) and [conclusion](arms/explanation/5/decision.json) describe the uniform versus late-weighted tradeoff and unresolved alternatives. The apparent gain over averaging could arise from other effects, including position-dependent noise. The planner proposed removing offsets in a later test. That proposal fell outside the five-round budget.

All three arms received a catalog of methods. The menu included least-squares coefficients, basis functions and the linear power. The agents could combine these options into new experiments. The explanation arm supplied an informative mechanistic test and selected a statistic consistent with the synthetic data law. The slope basis came from the common catalog. The predictive diagnostic below was applied by the coordinator. None of these observations establishes independent derivation of the data law, a physical explanation of a real specimen, or autonomous construction of the paper's architecture. See [the original paper, Section 3.1](https://arxiv.org/pdf/2202.03242#page=6).

## Reproduction and records

- The complete v3 [planner packets](arms/) contain locked prompts, hypotheses, outputs and role digests. Each isolated call receives only its own preceding decisions and development metrics. The planner runs on the same high-reasoning model for all 18 calls. The role definition is study-local. To replay, use the v3 revision in freeze.json. Stage method_designer.md in the v3 agents resource directory and run replay.py with open, alternative or explanation. Cached decisions are checked against each packet and role digest. No live calls are needed to replay recorded decisions.
- Use the [historical generator](../../coordinator_data.py) and the four public MNIST archives listed there. The coordinator directory must contain views.npz and grading.npz. Training rows 0–53,999, validation 54,000–59,999. Development input is the first 60,000 rows of images, quiet and noisy in views.npz. Locust workers consume only these view arrays plus configs.json. The shared baseline is the corresponding prior validation result. Development uses worker.py dev, one isolated directory per job. The model catalog includes custom unsigned block-normalized HOG with 8 orientation bins. No pretrained features.
- The [selection](selection.json) records the choices before grading. Use prepare.py to create the fresh test inputs after selection and predict.py final for the frozen designs. Each final worker sees images and traces and outputs group IDs. The [prediction lock](prediction-lock.json) includes the merged archive, scoring program, model choices and per-restart diagnostics. Combine all locked.npz keys from each final job to replay the merge. File hashes record the original outputs. New archives may have different byte serialization.
- To audit without refitting, run grading_check.py with the public t10k-labels-idx1-ubyte.gz argument. The archive contains cluster indices only. The coordinator's grade.py uses one-to-one assignment of groups to digits separately on every test cell, so accuracy measures cluster recovery with post hoc matching. Seed intervals resample the 10 matched restart IDs, keeping images and noise fixed. The suffix probe assigns a trace to a training cluster from the first ten samples and predicts the remaining ten using that cluster's training average. The training mean of the suffix is the reference. No suffix enters cluster choice for prediction. This diagnostic measures the information in the selected partitions under one common predictor.
- The analyst and reviewer received comparative evidence after grading with group names replaced by arm1, arm2, arm3 in open, alternative, explanation order. All grades, forecasts and reviews are available. These models evaluated claims after the choices were locked.

## Visual comparison with PIMA

[Figure index and reproducible plots](figures/README.md) · [PDF with MNIST Figures 2–5 and Table 1](figures/MNIST-comparison.pdf)
