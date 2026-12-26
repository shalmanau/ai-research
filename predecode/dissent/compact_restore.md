# Recovering a weak-plane constraint after reduced-rank fitting

This extension fixes a more stringent calibration population before scoring it. The preliminary 1,536-row English en_dose scores are known. With the original synthetic reference, E5 and a negative rank-two projection on its last residual stream both gave 384 correct positions. The ordinary rank-two ridge fit was closer to the native embeddings by cosine, yet gave only three positions. These are calibration commands used to estimate that ridge fit. Original English classification comparisons have also been seen. The STS embeddings and any new corrective operators below have not been evaluated. These experiments test a concrete explanation using new calibration inputs and do not claim independent confirmation of the original method.

## Operators

Use the identical fixed checkpoint, V, b, training tokens, ridge regularization and full FFN F as before. Let R, Y and F(R) be column vectors. Let P=VVᵀ and let PU=UUᵀ be the fixed random same-rank alternative derived from NumPy normal columns at seed 745115 after centering and QR, as in random_bias. Define T_r as the affine reduced-rank ridge fit of rank r, from en_dose tokens only. Its intercept and training error convention match the earlier teacher. Keep full, skip, project and teacher as four shared controls. Add eight changes.

1. The primary composition teacher_project has Y=(I−P)(R+T₂(R)). An output projection uses 768 entries of V in addition to two 384×2 factors and one 384-element intercept, for 2,688 stored scalars. It can be applied before final LayerNorm with 3,072 matrix-entry products per token.
2. teacher_random uses PU in that expression, changing only the choice of subspace.
3. random_skip uses Y=(I−PU)R as an alternative to project at identical parameter count.
4. optimized fits a rank-two teacher directly in the orthogonal complement. With row-activation notation from channel_compact.md set W to the two largest eigenvectors of (I−P)BᵀGB(I−P), L=BW, H=W, offset=(I−P)mean(F)−H Lᵀmean(R). Compose the output residual (I−P)R with H LᵀR+offset. This is the best penalized rank-two fit of the part of F perpendicular to V. It has the same storage and cost as the primary composition.
5. rank3 uses Y=R+T₃(R), matching stored scalar count.
6. rank4 uses Y=R+T₄(R), matching the 3,072 matrix-entry products.
7. full_project has Y=(I−P)(R+F(R)). No computation saving.
8. full_random uses PU in place of P in full_project. No computation saving.

The three targeted projected operators and the previous project predict an exact two-dimensional nullspace after final LayerNorm and sentence normalization in real arithmetic. Keep the same directions derived from the frozen gains and bias, and check all projected embedding products within 10⁻⁶ in FP32. This is an analysis of the last FFN only.

## Measurement

For the order protocol take the 1,536 training IDs in results/channel_packets/en_train.npz, which were selected to exclude duplicate canonical spellings with en_dose. Check this separation and the complete disjointness of test IDs. Use the same frozen uniform12 F16 reference from synthetic tokens, and en_train F16 packets split into three nonoverlapping 512-row prefixes and one repeated full 1,536-row set. Use one fixed permutation per block, seeds 847103+37 i. Do not select blocks. Apply the same moment3 solver, checking orders and acceptance. Recompute the native vectors using a separate pass and compare them to the archived en_train rows (max error 5 × 10⁻⁵). No new fitting or retuning.

Compute topic and intent on all English and Korean MASSIVE official tests, directly and after each of the four maps. Keep the previous heads and report decision agreement, absolute accuracy, and the same fresh-text audit. Direct full, skip, project, teacher answers must match the earlier files. Include all sixteen original STS comparisons of compact_similarity without changes. As an additional sink for the same forward pass, record the eight additional variants' direct and mixed similarities on every one of the twelve STS test files and report Spearman and Pearson. Do not reselect the split or add new calibration on STS. The extra STS numbers omit estimated maps. Preserve the entire original STS script and lock from before this extension. No unmodified STS estimate has been observed. No speed claim is based on these formulas.
