# Transport review map

The main comparison concerns ideal continuous output laws of finite-seed, possibly noninjective generators. The order of limits matters. $B$ denotes the total number of equiprobable seed values, not the number of bits. For the growing-seed results, matching the branch preimage weights remains essential. Restricted finite-reporting experiments live in a different project and are outside this review.

## Core mathematical notes

1. [T1 and T2 audit](README.md) independently checks the finite multiplicity bound and derives the one-unit clipping-aware upper bound for continuous subtractive activation dithering.
2. [Two endpoint regimes](growing-seed.md) and [the critical curve](critical-envelope.md) identify a critical movement of order $B^{-2}$. The normalized leading TV cost changes from $1/6$ to $1/8$ along a sharp three-part curve. One explicit scalar Gaussian construction attains every point.
3. [Per-teacher extension](per-teacher.md) gives sharpness for each smooth regular teacher with nonzero inverse-volume gradient almost everywhere and formulae for ordinary Euclidean length or Wasserstein-1. [Squared-error extension](rms-envelope.md) handles mean square and Wasserstein-2 via a separate quadratic phase problem. [A counterexample](weight-condition.md) shows why the Wasserstein-only version cannot simply delete the branch matching requirement.
4. [Finite convex witness](convex-certificate.md) provides a direct sampled certificate. [Both KL directions](kl-envelope.md) have a different $B^2$ normalization and a $1/12$ phase subtraction. Their upper construction covers all output slots, including the tails, because reverse KL can diverge on arbitrarily small holes.

## Restrictions with implementation consequences

* [Residual cardinality](translation-budget.md) gives a necessary and sufficient asymptotic threshold for the active unconstrained RMS–TV frontier in a full-dimensional class. $M_B/B^{2d}\to\infty$ is required for a cap $M_B$ on distinct translations per branch. It does not impose a storage lower bound on formulas generating the translations.
* [Residual grids](residual-lattice.md) contribute an additional squared-error charge $\sum_j\kappa_j^2/12$ where $B^2\delta_j\to\kappa_j$. An explicit one-dimensional shifted final-residual quantizer attains the adjusted limit. This is different from quantizing every hidden site.
* [Offset banks](dither-banks.md) establish an asymptotic distinction between equally spaced and independent fixed banks of scalar dithers at the same leading RMS. The expected random-bank TV is of order $B^{-1/2}$ while the equispaced TV is of order $B^{-1}$. A continually refreshed continuous offset instead produces the bank-averaged law. These three objects must be kept separate.

## Checks and boundaries

[Validation results](validation-results.md) include 37 paired LP checks for the absolute movement cell, 30 paired QP checks for the quadratic cell, local convex support inequalities, geometric identities and a direct finite-bank calculation on a smooth analytically specified teacher. Separate protocols precede each run. These are checks on mathematical calculations, not evidence of deployment quality on a trained generator. New theoretical claims require external review and remain subject to prior-art checks.

The distinct T6 study of non-subtractive rounding and physical step refinement is indexed [here](../moment/README.md).
