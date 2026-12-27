# T2. Continuous dither development outcomes

The [gate](protocol.md) was passed on two of three development models. This supports a confirmatory test of **these two particular quantizers** on independent model fits. It does not show improvement on all three, superiority to simpler mitigations, or fidelity to the source data. The separate H8a static-versus-weight-only promotion gate failed.

All columns below except normalized RMS are in probability units. The first is a lower-witness estimate, the second is an upper-witness estimate. Neither is asserted to be the exact TV. The two gap columns are simultaneous one-sided Monte Carlo lower bounds for the difference between the true total variation distances to the continuous teacher. Each family uses Bonferroni at 95%.

| Model | Static lower | Dither upper | Gap, Bernstein | Gap, Hoeffding | Weight-only TV | RMS, static / dither | Overloads |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Power](results/power_pilot.json) | .13261 | .00879 | .11589 | .09028 | .00777 | .529% / .519% | 0 |
| [Kin8nm](results/kin8nm_pilot.json) | .09909 | .01127 | .07867 | .05430 | .01069 | .789% / .788% | 0 |
| [White wine](results/white_pilot.json) | .03093 | .02045 | −.00070 | −.02306 | .01812 | 1.068% / 1.070% | 0 |

Each fit uses 16,384 paired draws, with common seeds across tasks. Absence of observed overload on the dither path does not imply a zero overload probability. The certificates charge the full unit cost for each overload. These are bounds under smooth-proxy and ideal continuous arithmetic assumptions. The strong gap in Power despite nearly equal RMS illustrates an error missed by measuring the changes to individual vectors only.

At the selected standard deviation .01, the post-output Gaussian control has upper-witness estimates .4081, .7273 and .8676. These loose values do **not** show that smoothing fails. Neither a full-resolution TV bound nor a large TV lower witness alone establishes harm on a coarse observation or useful decision. The [T3 study](finite_protocol.md) treats the actual discrete output separately. Its severe undercoverage metric differs from this one.

An independent implementation of H8a on each checkpoint checked 512 samples. Per-row deviations in lower-witness integrands under the two implementations were below 6e−12. Detailed checks include inverses, numerical derivatives and weight-only TV for [Power](results/power_check.json), [Kin8nm](results/kin8nm_check.json) and [White](results/white_check.json). [Independent theory audit](../../review/transport/README.md). Origin of each code and data dependency is tracked in the lab journal.
