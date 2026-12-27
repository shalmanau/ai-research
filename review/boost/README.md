# Independent replay of the exact stream decoder

An isolated checkout of local team commit 624327974a38c0c75d9e7e8640e6b30c1ee56b4c was built in a separate Python 3.12.14 environment from its requirements file. All public data and the CatBoost shared library were reacquired and hashed. The replay included H3, H4, and H5a with the AReM correction. We did not independently repeat H5b's native training competition here. This replay used the team's harness. It is not a second implementation.

The [replay log](replay.log) shows all 39 regenerated score files matching the reference binary64 prediction hashes and diagnostics. All 36 first-pass and three corrected score files were rewritten, as also checked by differences in run timing from the committed references. The 12-task, 3-seed, corrected total is **9,834,423** predictions. The validation and train copies of AReM overlapping test were excluded, with all three pairwise repeated 32-sample window counts zero. 

| H5a natural order | Original | Replay | Replay 95% task bootstrap |
|---|---:|---:|---:|
| Dense / proposed scoring time | 1.231× | 1.228× | 0.918–1.807× |
| Best including separate caches / proposed time | 1.010× | 0.985× | 0.835–1.230× |

Wins against the stronger control remained at 3 out of 12. This confirms failure to reach a meaningful general acceleration. See [per-task times](results/H5-clean/score-tasks.csv) and [decision report](results/H5-clean/score-decision.json). The system was shared. CPU affinity isolated the main process on one logical core. Other work used the same cgroup and a short overlapping test ran during the final AReM processing, so small timing changes merit no interpretation.

The projected model is a distinct, frozen ensemble with dyadic leaves. The reference for the zero-mismatch claim is **that** model's dense prediction. In fact 9,580,561 projected scores changed from the untouched CatBoost model in binary64, up to 1.401e−10 in magnitude. The [H3](results/H3/decision.json) and [H4](results/H4/decision.json) pilot outcomes also reproduce the need for the stronger speed comparison.
