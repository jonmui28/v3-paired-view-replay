# PIMA comparison figures for paired MNIST

[Seven-page PDF](MNIST-comparison.pdf) · [All 10 high-resolution PNGs and CSV tables](MNIST-figures.zip) · [Prompt experiment](../STUDY.md) · [PIMA paper, pp. 6–8](https://arxiv.org/pdf/2202.03242#page=6)

**[PIMA and v3 side by side](paired/PIMA-v3-side-by-side.pdf)** · [Read the seven comparisons](paired/README.md) · [Download the paired PNGs](paired/PIMA-v3-panels.zip)

This packet follows the image and trace benchmark in Section 3.1. The main v3 example is the agent asked to avoid PCA. It had the highest average joint accuracy among the three selected methods. All plots marked start 0 use the first restart consistently, including when its performance is below average. All reported v3 accuracy values outside the follow-up sweep come from the archived group assignments. Matching assigns a distinct digit to each cluster to maximize test agreement separately for each input condition and restart.

| PIMA panel | v3 comparison | How to read it |
|---|---|---|
| [Figure 2](panels/figure-2-paired-inputs.png) | Same test images paired with 20 noisy readings | One specimen per digit, drawn from the original study order. The slope of the trace contains the digit. The mechanical-test branch is outside this comparison. |
| [Figure 3A](panels/figure-3a-v3-clusters.png) | Actual four v3 designs, low noise | Principal axes of each joint feature array for display, fitted on training rows. Test digits provide the colors after fitting. The accuracy table summarizes the full original representations. |
| [Figure 3B](panels/figure-3b-dimension-check.png) | Follow-up fits at 1, 2, 3 and 4 dimensions | A separate diagnostic added PCA after combining the selected image-edge and trace features. PIMA learned an encoder. The counts of coordinates are comparable, their information content can differ. |
| [Figure 4](panels/figure-4-empirical-prototypes.png) | Low- and high-noise groups, traces, digit galleries | V3's k-means cannot synthesize images. Pixel averages use training membership, trace curves are raw training means, and the gallery shows measured test images. |
| [Figure 5](panels/figure-5-alternative-mean.png) | Six confusion matrices, averaged across ten starts | Paired, image-only, and trace-only assignments under both noise levels. [Start 0 counts](panels/figure-5-alternative-start-0.png) correspond to the same samples and fit as Figure 4. |
| [Table 1](panels/table-1-accuracy.png) | Matching summary statistics | Joint means and maxima, plus the best single-channel scores. Published PIMA entries are transcribed from Table 1. We did not execute the original PIMA network. |

## What to look for

At start 0, joint accuracy for the avoid-PCA design drops from 98.81% to 84.58% with stronger trace noise. Of 1,032 test images of 2, only 65 match cluster 2 in that noisy run. The two prototype images matched to 1 and 2 both look like 1s. The cluster matched to 3 absorbs much of the 2 population. The [counts](confusions.csv) let you check how this changes when averaging over all restarts. Separate fits can split one class and merge others, even when the two-dimensional scatter shows distinct colors.

In the **additional dimension check**, ten 1D fits all achieved perfect test matching in the low-noise condition. That result uses a post-study transformation and a synthetic channel that encodes the digit directly. It is not the selected v3 model's performance, an image-only result or a measure of the agent's ability to discover the trace law. The follow-up uses no class vector for fitting or dimension selection. Results for every tested dimension are retained.

### All four sets of confusion matrices

- [PCA control](panels/figure-5-baseline-mean.png)
- [Open search](panels/figure-5-open-mean.png)
- [Avoid PCA](panels/figure-5-alternative-mean.png)
- [Explain the measurements](panels/figure-5-explanation-mean.png)

### Reproduction

1. To render the plots from the archived geometry, check out this repository and install Python, NumPy, SciPy and Matplotlib. From this folder run `python render.py PATH_TO_MNIST`. Pass the folder containing both compressed MNIST test archives from the [study generator](../../../coordinator_data.py). The renderer checks their digests and applies the saved test permutation and noise seed. It reads the parent study's [frozen group archive](../locked.npz). [All 240 scores](restarts.csv) must agree with the original [grades](../scores.json).
2. To recover coordinates from scratch, generate the coordinator arrays using the study documentation and run [the test-data preparer](../prepare.py). With NumPy, SciPy, scikit-learn and threadpoolctl, run `python capture.py` in an isolated folder with [predict.py](../predict.py), [selection.json](../selection.json), locked.npz, and the final views.npz from the prompt study. Use the configuration recorded in the worker receipts when possible. Capture replays the original worker at seed 0 and returns coordinates only after the group vectors for the four quiet designs and the featured noisy design match in all three views. Different numerical libraries may fail the exact check. See [worker and input hashes](geometry.json). Raw digit archives and labels are excluded.
3. The plotted coordinates come from a projection fitted using the training rows only. Figure 3B uses four k-means++ initializations per fit, ten restart IDs and 100 Lloyd steps at most. All variants use the same frozen no-PCA image and trace features before the new projection, which is fixed to the start-0 representation. [Dimension results](dimensions.csv) are scored separately from the 240 original cells. Figure 4 orients the first axis toward increasing trace average. Group averages are connected to their projections. Grid examples use 21 quantile ranks within each joint group, sorted by the through-origin coefficient of the observed trace. This ordering is a plotting choice. It does not identify a generative model.
4. No original paper figures were reused. Published numbers and panel meanings are from [PIMA Figure 3](https://arxiv.org/pdf/2202.03242#page=6), [Table 1 and Figure 4](https://arxiv.org/pdf/2202.03242#page=7), and [Figure 5](https://arxiv.org/pdf/2202.03242#page=8). Differences in training, feature counts, synthetic draws and missing-view inference limit direct method comparisons.
