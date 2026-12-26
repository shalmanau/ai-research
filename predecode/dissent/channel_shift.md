# Do the shapes of the weak modes survive a corpus shift?

This follow-up was designed after observing the E5 channel_replicate results on 512 matched-domain or 512 Tatoeba calibrations. While the bottom-two projector yielded 5,376/5,376 channel hits in-domain, only 176/5,376 were recovered across domains. The mean corresponding-feature Pearson correlation for this descriptor remained high at 0.949. On separate in-domain data, corresponding q₂/q₁ values correlated better than |q₂|. No ratio-based prior was tested for recovery before specifying this experiment.

**Split and selection.** Use raw, unmodified F32 correlations from channel_replicate, with 1,536 fixed English MASSIVE examples versus the target member of 512 Tatoeba pairs. Reuse the exact original selection, permutations and verification IDs. Designate Russian and Korean for development only. No individual results of the new priors on the other 12 languages may enter selection. Earlier weak2, second and plain scores on these 12 languages are already known. Choose by total correctly recovered channels over the two development languages, then by the lower of the two hit counts, then by listed order. If no candidate beats plain λ=2, retain the least unsuccessful candidate for one transfer assessment. Apply exactly the same chosen setting to the other 12 languages, to the matched MASSIVE data and to held-out test predictions. Do not select by classifications. Score equality with the same frozen English predictor and store all predictions.

**Candidate priors.** q₁,q₂,q₃ are ascending unit eigenvectors of each matrix. Define w₂=q₂/max(|q₁|,10⁻⁶), w₃ analogously. The reason for division is that q₁ approximately encodes coordinate-wise activation standard deviations divided by LayerNorm gains. These ratios could cancel nuisance variation in those deviations. Use the existing per-coordinate centering, scaling and clipping of each descriptor vector. Penalize the sum of squared differences times a common scalar. Test these descriptors in this order.

1. Absolute w₂ and absolute w₃.
2. Absolute q₂ and absolute q₃.
3. Signed w₂ and signed w₃.
4. Signed q₂ and signed q₃.
5. The three-component combination |q₁|, w₂, w₃ with signed ratios.
6. The three-component combination |q₁|, q₂, q₃ with signed last two.

For each use penalty weights 2, 8 and 32. For signed descriptors the second side's two signs are unknown. Enumerate four sign combinations in order (++,+−,−+,−−) and retain only the orientation maximizing agreement measured on the λ=2 graph after initialization with this descriptor prior. Orientation scoring uses the unrounded soft matrix P. Maximize the inner product of P with APBᵀ. Use the unchanged λ=2 solver with 20 iterations, this same prior, zero anchor IDs and no extra data. For diagnostics only, compare the selected penalty alone with linear assignment, the initialized Sinkhorn solution, λ=2 without a prior, and the original bottom-2 and |q₂| methods. Include a control that permutes the associated target descriptor rows before orientation selection. Measure post hoc parameter similarities and row-level recovery if the true column order is revealed.

**Limits.** Same checkpoint and two source collections as earlier work. The development languages were previously used for in-domain algorithm comparisons. The held evaluation tests new method transfer across languages, not first use of those examples. Results of the extra sign search and parameter selection cannot be presented as compute-identical to the original weak2 solver.
