# S3. PathFM direct draw verification

The [gate](direct_protocol.md) failed. Predicting path-total CDF risk from the independent 128-sample iid log gave the right ordering of the cosine and ordinary Latin designs, but the largest absolute discrepancy over four designs was **0.08793**, above 0.075. The exploratory [ANOVA approximation](low_order.md) gave 0.08754. The latter is not a retrospective substitute for the primary test.

| Design at 16 samples | S2 ratio | First-order ANOVA | Direct relative risk | Replicate variance |
|---|---:|---:|---:|---:|
| Ordinary Latin | .6004 | .6008 | .6884 | .6892 |
| Cosine Latin | .4454 | .4474 | .4436 | .4457 |
| First four cosine | .4553 | .4467 | .4715 | .4773 |
| Arbitrary orthogonal | .5964 | .5884 | .5397 | .5464 |

Each entry averages the eight history-specific ratios within each of ten sources and weights sources equally. The denominator is an estimated iid risk at the same sample budget. S2 and ANOVA use the original iid log. Direct and variance columns use independent new runs. The twelve designs and five functionals are in [summaries](results/S3_summary.csv), [source-level results](results/S3_domain.csv) and [full metrics](results/S3_context.csv). Individual integrated-error estimates can be negative even though the theoretical risk is nonnegative. The reference sensitivity never resolves unknown tail bias of a midpoint sampler.

The experiment ran 225,280 forward samples from PathFM-125M, including 512 iid references per context. Every regenerated Gaussian input bank matched its original hash, all 80 contexts were present, no functional had a zero denominator, and there were no nonfinite outputs. See [model](results/S3_model.json), [input and output hashes](results/S3_hashes.csv), [per-batch timing](results/S3_costs.jsonl), [sampling overhead](results/S3_timing.csv) and [decision](results/S3_decision.json). Grouped inference used 3,898 CPU seconds. Forward timing is not a per-request serving benchmark.

## Unexpected instability

Large transient samples dominate several averages. For example, on one exchange-rate context the average **ramp** risk relative to iid for an antithetic cosine Latin design was 180.23, with estimated within-context SD 622.20 over twelve repeats. The empirical median over contexts for that same method was .795. Results in the table use the original protocol without trimming. A retrospective tally over the 225,280 generated paths finds 100 with at least one absolute standardized value above 100. The largest exceeded 59,000 history standard deviations. None of the 80 associated observed futures reached 11. That discrepancy does not by itself show miscalibration of such rare events. This panel has only 80 unique histories with mixed sampling designs. The [screen](tail_screen.py) regenerates the noise for **exploratory** diagnosis. Any outlier hypothesis or intervention needs fresh contexts, independent draws, numerical replay and comparisons with the model's released default stratification.
