# Recovery in the binary16 reporting experiment

Preliminary counts under the [locked protocol](recovery_protocol.md). Conditioning on exclusions from a separate reverse search (H10b, implementation archived by the boost group at 0b4a4aa). Full independent verification of negative certificates remains pending. The 3,254 records are test partitions of three **previously studied** fits. These are counts, not a population survey.

| Data | Held out | Controlled exclusions | Subtractive | Stochastic | Triangular | Output Gaussian |
|---|---:|---:|---:|---:|---:|---:|
| [Power](results/recovery/power-binary16-joint.json) | 1430 | 103 | 102 | 102 | 102 | 102 |
| [Kin8nm](results/recovery/kin8nm-binary16-joint.json) | 1229 | 319 | 318 | 314 | 319 | 319 |
| [White](results/recovery/white-binary16-joint.json) | 595 | 74 | 74 | 73 | 74 | 64 |
| Total | 3254 | 496 | 494 | 489 | 495 | 485 |

A controlled exclusion is an impossible standardized binary16 report under deterministic W8A8 with positive replay under both the original and the W8 weight-only model. On each of the 496 rows the remaining columns count recoveries if the simultaneous lower bound clears 0.01 in [midpoint units](recovery.md). This is a relative mass test. It is not a one-percent absolute probability of generating the row, and failure to clear is not proof of exclusion. The primary gate clears on Kin8nm and White. Every control also clears the same gate. There is **no claim of superiority**. The mechanism may affect detection based directly on an unsmoothed model likelihood. No improvement on downstream detection has been measured. Original-decimal reporting, unseen tasks, density calibration and finite-arithmetic validity require their own checks.
