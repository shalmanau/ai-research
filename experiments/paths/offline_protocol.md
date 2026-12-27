# S2. Predicting the value of randomized sampling from iid archives

Prospective follow-up after the [S1 correlations](results/S1_median.csv) were observed. No sampling-risk table has been computed. The ten S1 development domains and the 80 contexts are reused for screening. The upstream forecast model is frozen. No realized future values may be used for design selection.

## Questions

1. Can we estimate finite-ensemble errors of several distinct randomized sampling rules using only iid noise and output pairs? Use density ratios of **pairs** of noise vectors. Evaluate both raw and U-centered estimates, and explicitly measure sampling uncertainty and potential sign reversals. These predictions are useful only if they agree with separate direct draws.
2. Does a simple, fixed temporal ordering stabilize the CDF of path totals in a generative forecasting model at low sample budgets? A single known projection should be cheap. A meaningful result must beat competitive low-discrepancy designs and particularly the shipped midpoint stratifier in fresh direct experiments. Temporal rotations and LHS are existing methods.
3. How do less smooth downstream queries respond? The other S1 queries are secondary with no subset selection. Ramps in particular could be insensitive.

## Screen

Use all 128 iid draws of each S1 context. Compute finite sample integrated squared CDF errors relative to iid for ensembles of size m = 16 (primary), 8 and 32. Compare jittered equal-mass stratification in the latent mean alone, coordinate-wise full Latin hypercube, and LHS on all orthogonal DCT-II coordinates. Include the first four temporal directions only, the first nonconstant cosine alone, and a fixed arbitrary orthogonal basis (seed 129). Reuse the same, prespecified rotations across contexts. All candidates have exact Gaussian one-row marginals. The upstream deterministic midpoint design is not absolutely continuous and must instead be run directly. Sobol and antithetic controls are needed at that stage too.

Use paired Gini distances for the four S1 quantities and also marginal lead-wise forecasts. Normalize each query within context by its own iid Gini estimate, with an explicit degenerate-case check. The unnormalized risk estimates are unbiased, their sample ratios need not be. Report 10 domain means, a macro average and a leave-one-domain-out range. Avoid interpreting noisy negative estimates as actual gains beyond 100%. The centered estimate is primary. If mean-only stratification (one exact Gaussian projection) does not reduce estimated CDF error for path totals by at least 30% vs iid and 20% vs ordinary coordinate LHS, stop scaling it as a contribution. Do not select or refit a direction on a target context.

## Falsification and external validation

In independent analytic and simulation examples with known g, check bias, mean squared estimation error, sampling law, and direct agreement. Include a case with no signal along the chosen direction. Use the same raw iid archive size and test the high-dimensional failure mode. If stable, predeclare a direct forward-pass comparison. Forecast calibration and distributional Monte Carlo error are separate. A statistically significant difference in the latter need not meaningfully improve forecasting against actual outcomes. Any eventual evaluation against realized values must use disjoint targets and disclose possible pretraining overlap. A competitive scientific result also needs a mechanism or algorithmic advance beyond applying standard rotations to one model.
