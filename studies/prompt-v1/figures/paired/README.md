# PIMA and v3, side by side

[Open the seven-page comparison](PIMA-v3-side-by-side.pdf) · [Download the seven PNGs](PIMA-v3-panels.zip) · [Full v3 figure archive](../README.md)

The left panels are excerpts from [Trask, Martinez, Lee and Boyce (2022), Figures 2–5](https://arxiv.org/abs/2202.03242), released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The right panels use the frozen [v3 MNIST prompt study](../../STUDY.md). The final table sets the published PIMA numbers beside scores from v3. The published neural network was not rerun.

| Page | Comparison |
|---|---|
| 1 | [Figure 2 – Images and their simulated measurements](panels/02-inputs.png) |
| 2 | [Figure 3 – Original experiments: learned embeddings beside the four v3 designs](panels/03a-recorded-designs.png) |
| 3 | [Figure 3 – One to four dimensions: additional v3 diagnostic](panels/03-dimensions.png) |
| 4 | [Figure 4 – Generated images vs. observed examples and empirical cluster averages](panels/04-cluster-prototypes.png) |
| 5 | [Figure 5 – Published matrices beside v3 restart 0](panels/05a-single-fit.png) |
| 6 | [Figure 5 – Same publication panel beside v3 mean counts over ten restarts](panels/05b-mean-counts.png) |
| 7 | [Table 1 – Accuracy comparison in percentage points](panels/table-1-scores.png) |

## Interpretation

The featured v3 design uses oriented image gradients, averages of adjacent groups of trace readings and k-means. It was selected by the avoid-PCA arm on unlabeled development data, then featured here because it gave the highest held-out joint average among the prompt arms. Restart 0 is used consistently, including its large high-noise error. The averaged panel shows how often the same error recurs. PIMA does not identify the particular restart for its confusion matrices. Its table and plots need not describe the same fit.

The extra dimension sweep projects already combined features and runs k-means. The images in Figure 4 are empirical examples ordered by measured slope for display. V3's original system had no learned digit generator. The ten restarts describe initialization variation for the same examples. Results cannot be interpreted as a direct estimate of the effect of the architecture alone.

## Rebuild

From this folder with the parent study checked out, install Python with NumPy, SciPy, Pillow, Matplotlib and Poppler's pdftoppm. Obtain the two compressed MNIST test files as described in [the figure archive](../README.md). Save the [v1 preprint](https://arxiv.org/pdf/2202.03242v1) as paper.pdf, then run:

```text
python compare.py paper.pdf PATH_TO_MNIST
```

The exact PDF digest and publication source are in [source.json](source.json). All paper panels are cropped in page coordinates on the original letter-sized PDF. If arXiv changes the file packaging, check its version and pagination before regenerating. The script reconstructs all 240 score cells from the frozen cluster assignments, compares them with the study records and verifies the geometry archive digest. PDF and PNG outputs use the same panel layout. No labels or test scores were returned to the planners.
