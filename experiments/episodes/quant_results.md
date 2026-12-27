# Can we compress a whole family of run alerts?

The two tasks have different answers. For a fixed binary predicate, duration and alert threshold, one frontier retained the entire ternary decision table without error. If the receiver also requires accurate probabilities on a coarser grid, a nontrivial fraction of those tables cannot be reproduced. Large changes can be necessary even when a solution exists.

These are two exploratory deployments. Both panels were inspected for other purposes before the [numeric](quant_protocol.md) and [alert-constrained](grid_protocol.md) protocols. We predeclared the primary comparisons separately and did not select a resolution after scoring. All results are deterministic for the supplied empirical distributions, conditional on their member counts and order. The 146 PathFM cases are drawn from only 80 histories in 10 archives. Treating the three thresholds per history as independent trials would give spurious precision.

## All decisions at one threshold

EUPPBench has 20 positions and duration four. Each input record has 17 starts. Across 133,590 records, encoding and decoding the [possible-alert frontier](alert.md) matched both sharp comparisons at level 0.2 on **20,439,270** subperiods. On 240 PathFM history-cutoff pairs with 29 starts, all **104,400** subperiods matched. “Must alert” refers to the set of laws compatible with the **two-length** table. It need not match all decisions from additional information. See [the missing-data audit](../../review/e4/README.md) for serious miscalibration relative to observations.

The logical code uses $2n$ bits, with an information minimum of $\lceil \log_2 C_{n+1}\rceil$ bits per record under arbitrary input laws. Here $n$ counts possible window starts. EUPPBench needs 34 bits with this code, with minimum 29. A naive two-bit ternary table there uses 306 bits. A competent competitor would encode the two monotone frontiers separately using 68 bits.

| Fixed code | Weather hard, bits | After DEFLATE | PathFM mixed, bits | After DEFLATE |
|---|---:|---:|---:|---:|
| One frontier | 34 | 17.41 | 58 | 36.60 |
| Two frontiers | 68 | 25.71 | 116 | 62.30 |
| All tri-state answers | 306 | 37.53 | 870 | 143.78 |
| Original count arrays | 198 | 81.00 | 456 | 277.53 |

Measured [weather](results/quant/weather_payload.csv) and [PathFM](results/quant/pathfm_payload.csv) bytes use bit-packed streams, one zlib run at level 6 per panel and subset, stored in source order. The compressed numbers are average bits per row with no random access. They are not lower bounds. Raw widths exclude common tabular metadata, byte alignment between records and indexing. Decoding the two frontiers to random-access integer arrays takes $O(n)$ words of working memory. An interface with a single direct risk for each subperiod can encode its own monotone binary decisions readily too. We measure the reduction from the ternary partial-identification problem to one frontier.

## Numeric grid releases

The [minimax theorem](quantization.md) protects every endpoint and entry at once with a shared shift. In practice one can also solve the instance-specific minimax problem by integer bisection. At scaled tolerance $e/(mR)$, require each integer output difference to be within $e$ in cross-multiplied units. For an upper endpoint use its clipped target. Omit the upper inequality if the allowed band reaches $R$ in output units. All other bounds remain difference constraints. Because a lower endpoint is a maximum of short upper ones, adding every upper comparison suffices. The resulting graph has $O(n^2)$ edges. Integer shortest paths and monotonic feasibility in $e$ give the optimum. The alternative phase search needs only the at most $2n$ distinct discontinuity phases from [the encoder](quant.cc). 

Primary resolution $R=15$, four bits per entry. The primary metric is the per-table maximum error over all entries and both endpoints of all subperiods, then averaged across the specified rows. Values below are percentage points. The last two columns instead measure the **worst** such table for each method.

| Release | Weather mean | PathFM mean | Weather worst | PathFM worst |
|---|---:|---:|---:|---:|
| Independent nearest | 7.15 | 12.22 | 40.00 | 29.27 |
| Round cumulative potentials to nearest | 4.90 | 5.81 | 6.27 | 6.61 |
| Largest-gap shift | 4.48 | 5.49 | 6.27 | 6.25 |
| Best feasible raw entries only | 7.15 | 12.27 | 40.00 | 29.27 |
| Best shared phase | 4.28 | 5.21 | 6.27 | 6.09 |
| Exact joint optimum | 4.24 | 5.14 | 5.88 | 6.04 |

The joint optimization gain over the largest-gap shift is 5.3% on weather and 6.3% on PathFM. Both miss the 15% relative and 0.5 percentage point absolute requirements. On weather, encoding the joint optimum took 32.3 CPU microseconds per table vs 1.80 for the largest gap and 4.02 for best-shift search. These are batch CPU costs on one shared host including wrapper overhead. We do not promote the expensive optimum as a general deployment recommendation.

One of 146 independently rounded PathFM tables was infeasible. We included its clipped arithmetic outputs only as a numerical comparison. [Weather](results/quant/weather_quant.csv) and [PathFM](results/quant/pathfm_quant.csv) summaries include a control restricted to feasible independent releases. The sharp interval given the **display** under independent rounding can be much wider than its plug-in value. On the weather hard subset the [exact mean width](results/quant/weather_bands.csv) rose from 7.47 to 56.56 percentage points, and only 4,693 of 12,454 decisive cases remained so. This is a conservative inference result about what a recipient knows from the display. It is not the measured error of the original forecasts.

## Insisting on the original decisions

The [capacity theorem](threshold_grid.md) and an independent negative-cycle check agreed on every input. We imposed one or two integer difference constraints per right endpoint to enforce the original frontier, then solved the minimax problem on the surviving cases. The controls include searching **all** shared phases for one that preserves every comparison. The following are percentages of rows with all decisions preserved and a valid numeric table. Each candidate uses the same $R=15$ grid as above. 

| Release | Weather, 14,097 hard | PathFM, 146 mixed |
|---|---:|---:|
| Unconstrained numerical optimum | 33.58% | 46.58% |
| Decision-preserving phase if one exists | 62.13% | 62.33% |
| Any decision-preserving grid release | 95.18% | 88.36% |

The constrained solver found 13,418 and 129 such releases respectively. Among these paired successes its mean maximum error rose from 4.20 to 6.08 percentage points for weather and from 5.07 to 6.99 for PathFM. Worst errors of 20.00 and 48.39 points are material. Thus exact preservation of threshold decisions can coexist with misleading numerical probabilities. At $R=7$ feasible shares were 80.53% and 76.03%, at $R=31$ they were 100% and 99.32%. The prespecified 95% utility requirement at $R=15$ was missed on PathFM. Stop the practical superiority claim.

An exact-original fallback with a flag bit averaged 136.18 raw bits per hard weather record and 255.55 per mixed PathFM record. The unconstrained four-bit release plus a separate exact frontier needs 166 and 286 raw bits, respectively. It is numerically more faithful, but the frontier can disagree with decisions taken from the rounded numbers. Full tables, histograms of minimal feasible member counts and costs follow for [weather](results/quant/weather_grid.csv) and [PathFM](results/quant/pathfm_grid.csv). Optimizing the threshold label too would change the semantics of the original display. We report that only as a mathematical comparator.

## Reproduction

From the repository root, after caching E4 test results and S1 samples, build and run the following. Preserve the same unit of CPU time when comparing implementations.

```bash
g++ -std=c++17 -O3 -shared -fPIC experiments/episodes/quant.cc -o local/quant.so
python -m unittest experiments.episodes.test_quant experiments.episodes.test_grid
python -m experiments.episodes.quant_eval
python -m experiments.episodes.grid_eval
python -m experiments.episodes.quant_payload
```

