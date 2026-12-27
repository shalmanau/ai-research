# T5a. Reuse creates a measurable signal, but this detector misses the gate

The [prospective protocol](reuse_protocol.md) required AUC .85 and one-sided lower percentile .75 at fixed20 with groups of 64. **No model passes.** The extra damping term also failed. Do not select one of the alternate statistics, change batch size or promote this detector. The [asymptotic law](reuse.md) concerns fixed architectures as spacing tends to zero and implies no guarantee of strong power in these particular finite groups.

| Model | Primary AUC | Lower percentile | Unweighted | Diagonal only | Best direct / latent | Primary binary16 |
|---|---:|---:|---:|---:|---:|---:|
| [Power](results/reuse/power_metrics.json) | .6084 | .5557 | .5822 | .6047 | .5120 | .6122 |
| [Kin8nm](results/reuse/kin8nm_metrics.json) | .6345 | .5830 | .5515 | .6341 | .5146 | .6367 |
| [White](results/reuse/white_metrics.json) | .7384 | .6924 | .5187 | .7410 | .4951 | .7388 |

This is a fixed-model comparison with 4,096 independent fresh calibration draws and 256 groups in each arm per model. The same 36,864 observations per model are evaluated on both output grids. AUC is the chance a randomly selected shared-table group scores higher than an independently selected fresh-table group, with half credit for ties. The one-sided percentile uses whole groups and 4,000 stratified bootstrap replicates, with the three models treated as a family. All group scores, metadata, alternate sizes and bounded-differences sensitivities are in [results](results/reuse). Rerunning the inference from group scores reproduced every metrics JSON byte-for-byte.

The white-box phase features separate shared from fresh better than raw means and radial kernels on this panel. That is not evidence that the extra damping or the cost of the inverse is justified for an application. A weak one-bin detector also does not imply absence of dependence. Row marginals are identical by construction. A utility claim requires a separate application and budget, not just group separation.
