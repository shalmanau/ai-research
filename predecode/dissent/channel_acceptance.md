# Is a proposed order reliable?

This secondary diagnostic was specified after seeing full, strict, first 512 and noise runs, their scores and row-cosine diagnostics. No other sample-curve groups or cross-corpus test had run at specification. It uses no held-out classifications or true permutations to construct or accept a proposed order. All orderings and model evaluations use the frozen channels, channel_select and channel_scale studies. The calibration graphs used for fitting are reused for the diagnostic. This is an empirical rejection rule with no correctness guarantee.

For a proposed map p from source rows to target rows, let A,B denote the usual standardized (zero diagonal, centered, row-normalized) residual kernels at λ=2. Reveal column alignment according to p and compute S = A B[p,p]ᵀ. A candidate passes the primary check if and only if maximizing the sum of S over a bijection of rows by linear assignment gives the identity permutation. The test asks whether the assumed column correspondence predicts the same row correspondence. It uses all 384 columns, including the zeroed self entries. No additional updates or repairs.

Comparisons fixed here:

* Require each diagonal entry to beat every alternative in its own row strictly. This is a more conservative condition.
* Require the mean aligned row cosine across raw, λ=2, λ=0.15 to exceed 1/3. This rounded threshold was chosen between high and low scores observed on the earlier calibration conditions. It is not a predefined probability.
* As a deliberately naive reference, accept every map.

Methods evaluated are the fixed blind choice among four, each constituent candidate separately, and the zero-iteration multiscale initializer. Report number of true exact maps, accepted, false accepts, false rejections, exact fraction among accepted, and number of wrong channels among accepted. Evaluate per cohort, report pooled per-size curve and a separate pool of newly tested subsets (excluding subset #0 and #8 shared with the old interventions). The 1,024-command samples overlap pairwise by 512 commands. Subsets, languages and methods are not independent statistical units. Separately test small, noisy, full, strict and the two matched cross-domain regimes on their original permutations.
