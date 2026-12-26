# Does one need a gradual scale schedule?

Exploratory follow-up fixed after measuring the original first 512 samples and alternative edge method on all 16 languages. The strong plain equal-weight joint control on that first sample motivates this check. The new samples of the 9-point-per-language channel_scale study have not yet been evaluated. The prior can matter independently of the edge kernel. To separate them, keep the same initial joint descriptor scores on all scales, and compare the following assignments with the 20-step single-scale and 20-step sequential baselines already fixed in channel_scale.md.

* One fixed kernel and joint prior, 20 steps each for raw, λ=2 and λ=0.15.
* Equal-weight average of the three separately normalized graph messages, 20 steps, then the same one assignment. This is the plain joint control in channel_edges.md.
* Use the middle kernel for 60 steps with the joint prior. Also repeat 60 steps with a 12, 18, 30 sequential raw, middle and fine schedule. The same temperature rule applies by step in all variants. The 60-step controls have 60 graph products, matching 20 steps of the joint method. Their numbers of Sinkhorn normalizations differ.
* Use channel_scale's zero-step multiscale descriptors, the three independent fixed-kernel priors and identical calibration IDs and permutations in every case. The evaluation counts how many positions match and how many maps are perfect. It receives no future query data and the solver cannot use English labels, texts, aligned calibrations, means or feature IDs.

Report the full curve of all four sizes and 16 languages, with a second view restricted to subsets #1,2,3,4,5,6,7. The three 1,024 samples overlap by 512 rows, the original 512 (#0) and 1,536 (#8) use the old sample sets and fresh channel permutations. The seven other subsets draw from this same pool.
