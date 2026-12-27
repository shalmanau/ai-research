# I1. No improvement from a virtual observation

The [prospective screen](protocol.md) failed. In 3,200 windows across ten archives, the geometric-mean change in empirical CRPS for the 24-step sum was **+0.277%** relative to the AskTwice reimplementation. Positive means worse. Wins were 5/10. The promotion rule required −5% or better and at least six wins. All three Monte Carlo seeds produced worse average sum scores (+0.330%, +0.212%, +0.290%). Randomness here only measures path simulation variability. The draws do not constitute independent data replicates.

| Change vs AskTwice | Sum | Peak | Ramp | Energy | Variogram |
|---|---:|---:|---:|---:|---:|
| Virtual observation | +0.28% | +0.14% | +7.07% | +0.16% | +0.12% |
| Historical Pearson | −0.52% | +0.65% | +2.06% | +0.07% | +0.81% |
| Historical rank | −0.52% | +0.43% | +2.68% | +0.08% | +0.96% |
| Permuted coefficients | +1.05% | +1.47% | +23.91% | +0.44% | +1.39% |
| Independent | +10.51% | +21.96% | +138.17% | +2.40% | +14.70% |

The virtual response produced more plausible ramp predictions than the permuted mechanism. It nevertheless deteriorated by 88.67% on solar ramp CRPS, a failure hidden by later averaging. The extra forecast pass is substantial. In this single-thread CPU run the level, first-difference and paired hypothetical queries took a cumulative 227, 226 and 545 seconds respectively. Concurrent load varied, so these are resource costs rather than controlled timings. The alternate finite differences failed as well. Stop this method without refitting the two conditioning levels.

## Reproduction

From the repository root, run the following with PYTHONPATH set to the current directory and one BLAS/OpenMP thread. Model and metric environments may be separate. A single pinned file used a different target field. The checked-in reader handles both. The solar archive was run separately on the same backend before the other nine. The [inference metadata](results/inference.json) are combined here.

```bash
python -m experiments.innovation.probe
python -m experiments.innovation.evaluate --input local/i1 --dest local/i1scores
```

[Source effects](results/by_source.csv), [seed-level results](results/per_seed.csv), [aggregate effects](results/change_percent.csv), [lag diagnostics](results/diagnostics.csv), [model and software](results/model.json). The public panel may have been used during foundation model training. No confirmatory generalization claim follows.

## Backend replay

Kaggle Tesla T4 job lab-forecast-response-01 used an early data reader that expected the solar value field to be named target. Consequently solar is absent from the GPU replay. The full ten-source CPU result above remains primary. In all 2,880 common windows x, y and idx agree exactly. [Maximum absolute q discrepancy](results/t4/paired.csv) over all nine sources was 0.000336 in model coordinates. The sum CRPS contrast on that same subset was −0.163691% CPU and −0.163692% GPU, both far short of the −5% threshold. Removing solar changes the sign, highlighting source sensitivity. The compared executions also differ in package versions and archived context precision, so this is not attribution to the GPU alone.
