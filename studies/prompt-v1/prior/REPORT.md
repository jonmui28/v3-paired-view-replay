# How did the paired digit study compare to earlier work?

The [PIMA experiment](https://arxiv.org/pdf/2202.03242#page=6) adds a noisy measurement to each handwritten digit. The digit determines the slope. In the most recent [v3 trial](../STUDY.md), the leading prompt arm replaced principal components with image gradients (HOG) and smoothed the trace before combining them. **It improved on its paired PCA control by 2.70 percentage points on average. A simple fit to the unprocessed trace scored higher than both.** The control comparison used ten matched initializations. The 95% interval for the gain across restarts was −1.55 to +7.43 points. This interval covers only variation between restarts.

## Same observations and grader

The control jobs used the exact development and test rows from the prompt study and the archived noise realizations. Values are percentages averaged across ten seeds, with an equal-weight average across noise settings. “Image” means the raw image or a transformed image. “Trace” means the synthetic 20-vector or a transformation of it. Digit labels were held on the grading side and used to choose the optimal one-to-one permutation after assignments were frozen.

| Method | Training | Scored inputs | Low noise | High noise | Mean |
|---|---|---|---:|---:|---:|
| v3 avoid PCA, paired | Paired | Image + trace | 90.51 | 88.69 | 89.60 |
| v3 PCA control | Paired | Image + trace | 85.25 | 88.55 | 86.90 |
| v3 avoid PCA, trace withheld | Paired | Image | 79.16 | 77.80 | 78.48 |
| Adapted linear CCA + spectral clustering (new) | Paired | Image | 21.27 | 19.58 | 20.43 |
| v3 avoid PCA, image withheld | Paired | Trace | 91.55 | 84.35 | 87.95 |
| Raw trace k-means (new) | Trace | Trace | 100.00 | 94.33 | 97.16 |
| Fitted slope k-means (new) | Trace | Trace | 100.00 | 94.30 | 97.15 |

- **Signal source.** The trace data generator uses the true digit as the coefficient of a known time grid. Fitting a straight line through zero reduces each trace to one coefficient. The empirical standard deviation of the coefficient error on the test data was 0.038 and 0.271 under the two noise settings. Adjacent digits have coefficients spaced by one. This is a narrow benchmark for choosing which inputs to trust. Trace-only fitting cannot deliver an image-only prediction.
- **Missing channel versus separate training.** A joint fit followed by withholding the image at test still relies on the clusters learned from the paired set. Training from scratch using only traces can learn a better partition. Similarly, the 78.48% image score comes from the jointly trained winning arm; compare this with image-only scores cautiously. The label mapping is fitted separately for each view during grading.
- **A directly adapted historical method.** For [Wang et al. (2015), §4.1](https://proceedings.mlr.press/v37/wangb15.pdf#page=5) we ran a restricted linear CCA variant. We fitted two projections to training pairs, retained ten canonical coordinates, then used a binary symmetric nearest-neighbor graph on projected test images, the first ten normalized spectral coordinates, and k-means. As in their protocol only the first view enters clustering after training. We fixed ridge at 0.0001 and neighborhood size at 10 and reused the same graph embedding for every k-means seed. Their original used different observations, tuned hyperparameters on a separate split, and also evaluated deep architectures. This control estimates one specific transfer configuration. It gives no basis for ranking v3 against DCCAE on identical inputs. The first canonical correlation was about 0.78 for each setting and the second about 0.12. Only one canonical direction had a strong linear association.
- **Retrospective analysis.** The published paper and v3 outcomes were known to the coordinator. The explicit slope is an informed diagnostic. It was chosen after the benchmark and does not count toward agent credit. The control script and settings were recorded before submitting the new jobs. Neither the grading vector nor historical paper scores were given to the numerical worker. The original v3 choices stayed frozen.

## Which earlier papers informed v3?

The [original review response](../../../agents/role-responses.json) cited six abstracts, screened through 6 February 2022. The [search ledger](../../../agents/document-index.json) tracks two more admitted abstracts. None of the six cited papers reports the same synthetic trace task. Later adaptive agents received the study instructions and development evidence only. This comparison uses full publications after the historical study. For preprints with multiple revisions the link to the first version in the ledger documents what the original role could see.

| Cited source | What it evaluates and what transfers |
|---|---|
| L1 · [Wang et al., ICML 2015, Table 1](https://proceedings.mlr.press/v37/wangb15.pdf#page=5) | Paired rotated and noisy images, then spectral clustering using only projected images from the first view. CCA achieved 72.9%, DCCA 97.0%, DCCAE 97.5%. V3 used paired images and traces with training centroids. Its matched image-only inference endpoint is closer than its joint score. |
| L2 · [Wu and Goodman, 2018](https://arxiv.org/pdf/1802.05335) | A variational model combines subsets of views. In its MNIST application image and label are modalities. Label prediction and likelihood are different endpoints from v3's unsupervised grouping accuracy. |
| L3 · [Wang et al., 2016](https://arxiv.org/pdf/1610.03454#page=7) | Deep variational CCA measures downstream noisy-MNIST SVM error. Supervised prediction error cannot be subtracted from v3's clustering error. |
| L4 · [Deep multiset correlation, 2019](https://arxiv.org/pdf/1904.01775#page=6) | Classification and a noisy-digit embedding check using normalized mutual information and completeness. Its clustering NMI of 0.72 is not 72% accuracy. |
| L5 · [Jiang et al., VaDE, IJCAI 2017, Table 2](https://www.ijcai.org/proceedings/2017/0273.pdf#page=6) | 94.46% for image-only clustering on 70,000 MNIST records. This paper was also a comparison in PIMA Table 1. V3 averaged 78.48% on withheld-trace inference after a paired fit over the two noise settings. |
| L6 · [Cross-view relation transfer, December 2021 preprint](https://arxiv.org/pdf/2112.00739#page=5) | On a 4,000-image MNIST subset using pixel and edge views, 61.02% at 70% paired observations. That method tackles missing views in training. V3 has complete training pairs. |

## Other historical yardsticks

- [DEC, 2016](https://proceedings.mlr.press/v48/xieb16.pdf) reported 84.30% image clustering accuracy. [GMVAE Table 1, 2016 preprint](https://arxiv.org/pdf/1611.02648#page=8) reported a mean of 82.31% for ten groups, and 87.82% for sixteen. These papers supply image-only scores in PIMA's table. V3's 89.60% joint figure is numerically higher than the two ten-cluster scores. Its extra class-coded input prevents a claim of better image clustering.
- [COMPLETER, CVPR 2021, supplementary Table 5](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Lin_COMPLETER_Incomplete_Multi-View_CVPR_2021_supplemental.pdf#page=4) reported 97.17% for full Noisy MNIST with complete pairs. The second input is another within-class image with added noise. This is a useful two-view comparison, with a different source of class information.
- [PIMA Table 1](https://arxiv.org/pdf/2202.03242#page=7) gives joint means of 96.74% and 93.15%. Their equal-weight average is 94.945%. PIMA built in the linear response and a generative model. V3's explanation arm tested a through-zero coefficient supplied in the shared menu. The earlier [two-design adaptation](../../adaptive-v1/STUDY.md) achieved 92.34% on a different synthetic draw. All matched controls here concern the three-prompt trial.

## Audit and reuse

[Controls](controls.py) · [Scoring](score.py) · [Run settings](analysis-plan.json) · [Recorded controls](control.npz) · [All restarts](grades.json) · [Numerical versions and CCA diagnostics](fit.json)

To regrade the stored assignments, run `python score.py PATH_TO_COMPRESSED_MNIST_TEST_LABELS` using the standard test labels from [the study data preparation](../../../coordinator_data.py). To refit the controls use [the prompt study generator](../prepare.py), put only its final views.npz in a clean working directory and run controls.py there with the packages in fit.json. Controls use the first 54,000 training pairs and the last 10,000 test pairs. The CCA graph uses the test inputs simultaneously. Individual joint models instead predict against training cluster centers. Seeds are paired for reporting convenience and images are shared, so ten restarts do not constitute ten independent study populations.
