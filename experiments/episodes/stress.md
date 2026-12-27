# E2 robustness decision

These are exploratory measurements on the 2,880 development cases from E1. The [stress plan](stress_protocol.md) preceded the scores.

| Information | Mean width | Adjacent comparator | Reduction | Invariant at 0.20 | Resolved among adjacent ambiguous |
|---|---:|---:|---:|---:|---:|
| Locally repaired point moments | .03176 | .25183 | 87.39% | 96.74% | 87.09% |
| Raw, minimum repair plus .02 | .22512 | .34099 | 33.98% | 76.35% | 33.30% |
| Coherent point moments ± .02 | .16886 | .31855 | 46.99% | 80.94% | 41.16% |
| Raw, moving singletons, minimum repair plus .02 | .22462 | .38169 | 41.15% | 75.03% | 41.31% |

**The robustness hypothesis fails.** Every measurement-error stress misses the 50% width gate. The primary raw stress failed on both the first 360 cases and the expanded set. Within each stress the adjacent and full models have the same radius. The allowed radius has no confidence interpretation and may differ between stresses. The mean minimum repair of raw probabilities is 0.02313 at fixed singletons and 0.01468 when they may move. The latter stress can therefore have narrower intervals despite its extra freedom.

Even with an invariant action, an alert can disagree with the realized event. On the 1,021 cases ambiguous with adjacent raw bands, all intervals resolved 340, of which 48.24% disagreed with the observed event and the mean 1:4 loss was 0.50. At a 0.2 threshold the optimal asymmetric-cost action is often positive even when the most probable outcome is negative. Disagreement rates alone do not measure calibration. See [conditional results](results/stress_strata.csv). Do not compare the realized loss of differently selected populations as a treatment effect.

The global Euclidean projection has lower RMS adjustment, 0.00592 vs 0.01079, with 54.65% vs 55.68% near-zero run capacities. Width is 0.03503 vs 0.03176. The two entropy completions change the binary action on only 15/2,880 cases. E1's performance rejection remains. The solar case 227 required an OSQP restart. A separate Clarabel primal gave endpoints agreeing within 7e−7. Both solvers are available in [robust.py](robust.py). The linear sensitivity programs are distinct from these projections.

On the repaired table the elementary width is 0.0560, a 43.3% advantage for exact bounds. Keeping lengths through 5 gives 0.03242, already close to 0.03176. Those results justified checking a cheaper competitor built from run starts and ends, and attempting to refute the need for most measurements. See [the sparse table](results/sparse.csv), [the minimum fixed set](minimal.md) and [the new weather experiment](weather_protocol.md).

- [First 12 origins per source](results/robust_0_12.csv)
- [All 96 origins per source](results/robust_0_96.csv)
