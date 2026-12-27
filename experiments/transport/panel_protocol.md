# T4. Generalization test for the continuous dither certificate

T2 achieved the development gate on 2/3 previously seen model fits. T3 has encouraging Power fixed20 values and a vacuous binary16 lower bound so far. We now lock a **new dataset and model-fit panel** for the T2 intervention. This does not reopen H8a (static versus weight-only). No T4 model has been fit yet. Numerical source dimensions, split counts and covariances were checked in advance.

## Scope of evidence

Estimate TV to a specific ideal teacher law, conditional on the fitted teacher, with clipped subtractive dither versus the same weights and activation grids at zero shift. This identifies the effect of replacing a quantizer, taking level reconstruction and offset correction together. It does not show that a random perturbation is necessary, that the samples represent the data distribution well, or that dither improves a downstream utility. We will not infer a comparison of actual TV from two upper bounds or two lower bounds.

## Panel

All eight UCI sources and [archive hashes](t4_hashes.json) are mandatory. [Preprocessing](panel_data.py) and [input manifest](results/t4_split.json) fix the split. Use finite numeric records. Deduplicate identical vectors before splitting, keeping the earliest for ordered sources. Fit standardization, covariance and Cholesky whitening on training rows only. No repair, noise addition or test-driven feature truncation. Train a flow on a vector of observations, not for class prediction.

| UCI ID | Measurements | Dimension | Split |
|---|---|---:|---|
| 267 | Banknote wavelet statistics | 4 | unique vector |
| 291 | Airfoil operating conditions, frequency and pressure | 6 | group by angle, chord, speed and boundary-layer thickness |
| 1 | Abalone physical measurements | 7 | unique vector |
| 165 | Concrete formulation, age and strength | 9 | group by seven mixture amounts |
| 159 | MAGIC Gamma simulated telescope measurements | 10 | unique vector |
| 551 | Gas turbine operations and emissions | 11 | years 2011–13 / 2014 / 2015 |
| 602 | Dry Bean image statistics | 16 | unique vector |
| 194 | Robot wall-following sensors | 24 | file order with 32-row gaps |

For shuffled sources use the frozen grouping and 70/15/15 proportions on groups (seed 90773). The other sources keep their fixed partitions. Mixed and discretized measurements can be ill suited to smooth densities. The held-out mean log gain in whitened space relative to standard Gaussian screens for a nontrivial fitted teacher. It is not a proper comparison to a discrete data law. Keep every failure, including numerical and out-of-distribution failures. Unique vector splitting does not imply independence of all records.

## Models and simulation

Reuse the H8a training algorithm (boost code 21fad72, trigonometric conditional flow matching, two 64-wide tanh layers, time Fourier features, 16,000 Adam updates of 256, clipping each matrix spectral norm to 2.4 every 25 updates). Select a checkpoint from 2k, 5k, 10k and 16k by validation negative log likelihood with earliest ties. Only score the test density on the selected checkpoint. Use seeds 1201, 3527 and 5381 on every source. Record split hashes, train, validation and test checks, contraction constants and inverse accuracy. Treat these 24 teachers as fixed cases for numerical inference.

Use unmodified 24-step left Euler, W8A8 vs W8A8 with independent subtractive dither throughout, state caps from 4,096 teacher simulations times 1.15, tanh caps 1, W8 weight-only exact continuous TV as control. Compute T2 paired witnesses with 16,384 fresh iid draws per fit. Use NumPy default_rng with integer-list seeds [43003, source index, fit seed, i] for cap, Gaussian, dither and output smoothing, i=0,1,2,3 in this order, and 256-row batches. For speed the output smoothing diagnostic and supplementary controls below use the first 4,096 rows. Record CPU times, clipping, normalized RMS and raw moments. Check for any nonpositive determinant or failed inversion. Failed fits count against the gate.

For ordinary stochastic rounding (unbiased between the bracketing codes before clipping) use a separate uniform stream with i=4. Also use a 0.01-standard-deviation post-hoc Gaussian control on the static outputs. Evaluate these on the same initial 4,096 rows without attaching an unsupported TV guarantee to stochastic rounding. These strong sanity controls compare displacement and smooth functionals. Reproduce the T2 upper bound on the Gaussian control as a diagnostic only. Supplement with a direct estimate of the expected change of the teacher's own log density under each intervention. Keep these exploratory metrics separate.

## Gate

Compute the lower bound on TV(static,teacher) minus TV(dither,teacher) from the T2 protocol (Maurer–Pontil empirical Bernstein using unbiased sample variance and range 3). Bonferroni at .05/24 for individual fits. Report the corresponding distribution-free Hoeffding lower bounds, too. A fit qualifies if the paired lower bound is at least 0.05, both normalized RMS values are below .02, the held-out log gain is at least 0.03 nats per dimension and numerical tests pass. A source qualifies if two or more of its three fits qualify and the gap point estimate is positive for every fit. Broad transfer requires at least five of the eight sources. The distribution of fitted datasets, any dimension trend and any unplanned subsets are descriptive only. No added datasets or retraining in case of failure. Finite precision, different architectures and actual serving overhead are separate questions.
