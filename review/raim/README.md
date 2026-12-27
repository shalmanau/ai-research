# Checking whether judge errors became more independent

Working notes from an AI-assisted internal audit. [Protocol](protocol.md) · [independent recomputation](recheck.py) · [sensitivity analysis](sensitivity.py) · [raw summaries](results/)

## What repeated

I downloaded the [Onofri and Di Pietro verdicts](https://github.com/eOnofri04/raim-analysis/tree/1e56509d2ce6d368daddaf8e15a7a0914d28c920/verdicts/lp_probe) separately. All 16 compressed panel files matched the first analyst's files byte for byte. There are 7,595 labelled items and 121,520 judge predictions, after the source's exclusions. All 28 model pairs have nonzero unconditional error variance in both panels on each benchmark. This check concerns [RAIM Appendix D, figure 7](https://arxiv.org/abs/2609.39229). It does not evaluate the stacking algorithm.

For each pair let E be the binary error vector, Y the provided label, and let Z standardize each error column using its **unconditional** standard deviation. Write M = E[Z | Y] and R = Z − M. Direct inner products give

    corr(E_i,E_j) = mean(M_i M_j) + mean(R_i R_j).

This is the law of total covariance. The identity itself is standard. A separate analyst used the binary-label projection formula. I recomputed the two terms by direct centering and verified the identity to 1e-10. Both methods weight datasets equally after averaging unordered judge pairs. All contrasts below are instruction-tuned minus base.

| Quantity | Mean change | 95% cluster multiplier interval | Range upon removing one judge family |
|---|---:|---:|---:|
| Unconditional error correlation | −0.19846 | [−0.21246, −0.18422] | [−0.22006, −0.15608] |
| Contribution from label means | −0.23674 | [−0.24966, −0.22426] | [−0.25365, −0.19031] |
| Within-label contribution | +0.03828 | [+0.03000, +0.04724] | [+0.00653, +0.08847] |
| Within-label Spearman of released scores | +0.11251 | descriptive | [+0.09863, +0.12447] |

The paired multiplier uses independent unit-mean exponential cluster weights on the linearized covariance statistics within each benchmark, with 4,000 draws and seed 410. This quantifies uncertainty conditional on these datasets and judges. Removing one benchmark at a time leaves the within-label contribution change between +0.02136 and +0.06321. Results are heterogeneous. For example, on RAGTruth the change in the within-label component is −0.13620. The Spearman statistic excludes constant columns within each class, so the two panels can use different pairs.

## What failed to generalize even inside this audit

There are 2,639 matched positive and negative answers in the four datasets with at least 100 complete pairs. At the question level the panel's average ordering error falls from 0.33254 to 0.24282. Its pairwise correlation rises from 0.25767 to 0.30771 with half credit at ties. Treating a tie as an independent fair coin gives 0.19852 and 0.25768. But the [resolution check](results/resolution.csv) reveals that 15,190/15,190 Yi and 15,178/15,190 Gemma scores are exactly zero or one. Unobserved finer orderings are not recoverable. This motivates an exploratory sensitivity analysis which removes whole families based on the worst boundary rate over the sixteen files.

| Families retained | Δ binary correlation | Δ within-label term | Δ score rank | Δ pair-order error correlation |
|---|---:|---:|---:|---:|
| All eight | −0.19846 | +0.03828 | +0.11251 | +0.05004 |
| Six below 95% endpoints | −0.21406 | −0.02375 | +0.10959 | +0.03565 |
| Five below 50% | −0.17182 | +0.03815 | +0.10376 | −0.00702 |
| Four below 5% | −0.20636 | +0.03065 | +0.10651 | +0.01150 |
| Two below 1% | −0.47210 | −0.05670 | +0.06411 | −0.00963 |

Thus the direction of the conditional rank shift is more stable than the binary within-label term or the paired-order diagnostic. Filtering changes which judges are compared. It cannot undo any censoring. Neither the release nor the covariance identity determines what caused the boundary scores. The operational decrease in raw correlation reported by the original authors is real on their panel. That figure alone cannot distinguish shared class bias, shared difficulty, ties, thresholds, training and inherited errors. Further claims need fresh uncensored scores and a test of decision quality.

## Reproduce from the project root

Use Python 3.12 with NumPy, pandas and SciPy. Input data and adapted numerical tables are credited to E. Onofri and R. Di Pietro, [RAIM-analysis](https://doi.org/10.5281/zenodo.23233733), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The output tables here are recomputed derivatives under the same license. No benchmark text is included.

~~~sh
git clone --filter=blob:none --no-checkout https://github.com/eOnofri04/raim-analysis.git local/raim-audit-src
git -C local/raim-audit-src sparse-checkout set verdicts/lp_probe
git -C local/raim-audit-src checkout --detach 1e56509d2ce6d368daddaf8e15a7a0914d28c920
python review/raim/recheck.py local/raim-audit-src/verdicts/lp_probe
python review/raim/sensitivity.py
~~~
