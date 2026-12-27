# E4. What do interval summaries preserve about a forecast ensemble?

## Result

On held-out 2018 ECMWF forecasts in EUPPBench, two lengths of interval measurements certified 12,454 of the 12,517 actions that could be certified with **all** contiguous extrema on cases ambiguous given adjacent information. The retained fraction was **99.50%** (95% issue-day block interval 99.32–99.67%). This requires 33 fixed masks instead of the minimum universally sufficient 103 or the exhaustive 190. It gives a practical small panel when the sole permitted interface returns probabilities of interval extrema. It cannot exactly replace the larger panel for every input. An inexpensive competing lower bound derived from the spacing of successive run starts already certified 12,207, so the incremental gain over it was 247 actions, 1.75 percentage points of the hard set.

**The claim of a large advantage for the flow solver over strong cheap summaries failed.** The extra calculations recovered only 63 additional actions in the entire test set. When exact endpoints do matter, the two-round solver returned them with 39.70 masks on average on hard cases, versus 70.73 for the minimum fixed set with the same deterministic trimming. That is a 43.87% reduction (40.58–47.53%). The worst case still took 103. These are counts of distinct measurements. A model serving masks in a single fused batch may behave differently. Direct ensemble access or a native answer to the duration query would bypass this problem entirely.

## Design

[Protocol](weather_protocol.md) frozen e603f53 before fetching the observations, with additional comparators before evaluation. The smaller panel's explicit near-retention check E4b was added after 2017 data and before 2018 (1024c2f). Development summary d263c83 predates 2018 scoring. E4b is a secondary transfer check. The checks are conditional on this forecast system, these stations and this year.

For each of 122 public stations in five countries, every test issue day in 2018, and three binary indicators, each 51-member forecast supplies exact probabilities. The indicators are freezing temperatures, temperature above 18 °C and cloud cover at least 7/8. A hit requires four consecutive qualifying lead times from 6 to 120 h sampled every six hours. Four samples span 18 h. We make no claim about continuous conditions in between. A false alarm costs one and a miss costs four, hence act at risk 0.20. The hard set consists of cases where the sharp bounds conditional on singleton and adjacent probabilities permit both actions. This selection uses no observed weather or full risk labels.

The [closed form](adaptive.md) uses only the probability that a given length-four or length-five window consists of ones. It is sharp if those are the only measurements. The [full bounds](minimal.md) enforce all interval probabilities simultaneously. The two-round method recovers the same endpoints as the full one for every feasible input. All calculations are conditional on the supplied measurements. They quantify dependence ambiguity and do not provide confidence coverage for real weather.

## Held-out evidence

All 133,590 station-date-indicator cases had complete forecasts. Of these 14,097 (10.55%) had ambiguous adjacent-only decisions. The following comparisons use those same cases. Width is the mean distance between the upper and lower risks in percentage points.

| Information or rule | Width, pp | Resolved | Fraction |
|---|---:|---:|---:|
| Sharp adjacent | 50.93 | 0 | 0% |
| Maximum individual window and start-count upper bound | 15.26 | 8,879 | 62.99% |
| Full table, elementary counting bounds | 15.25 | 8,886 | 63.04% |
| Disjoint start clique and start-count upper bound | 8.30 | 12,207 | 86.59% |
| Two-length sharp formula | 7.47 | 12,454 | 88.35% |
| All contiguous extrema, sharp | 7.33 | 12,517 | 88.79% |

Mean width dropped 85.61% (83.85–87.51%) from adjacent information. Invariant actions reached 88.79% (87.37–90.20%). Both gates passed in every country. At the same time the full computation's mean width gain over the best simple control was 1.88%, only 0.141 percentage points absolute. Both stronger-control gates, 15% relative and 1 percentage point absolute, failed. The two-length upper bound is the chain form of the Hunter upper bound. The lower bound exploits the mandatory gap between long runs.

| Hard cases | Count | Full invariant | Two lengths | Retained among full |
|---|---:|---:|---:|---:|
| Cloud cover | 12,885 | 88.89% | 88.44% | 99.49% |
| Freeze | 315 | 86.35% | 85.40% | 98.90% |
| Warm | 897 | 88.18% | 87.96% | 99.75% |

Cloud cover accounts for 91.4% of hard cases. Equal-weighting the three event types yields 99.38% retention as a ratio of averages. The freeze group alone falls below 99%. The pointwise worst-case theory remains important because a missing query can move a sharp endpoint by at least 1/3 on an appropriate input.

Trimming masks with singleton-determined answers reduces the first round to 21.54 masks per hard case. Continuing only when required to match the full classification (act, stay inactive, or ambiguous) takes 24.77 on average and at most two rounds. Mean rounds are 1.11 for the action and 1.70 for exact endpoints. If the second round is expensive or infeasible, the first-round rule can abstain on ambiguous cases.

## Why a certified ensemble action can still be wrong

Matching observations for all 20 lead times are available on 101,846 of the 133,590 cases and 5,944 of the 14,097 hard cases. Among the latter the mean empirical ensemble probability was 28.50% and observed frequency was 62.79%. For the 5,279 hard cases with an invariant action and complete observations, the action differed from the realized binary outcome in 41.03% of cases. This is a decision with asymmetric loss, so disagreement alone is not a calibration test. On all complete cases the raw ensemble Brier score was 0.06073, the full-interval midpoint 0.06146, maximum entropy using all moments 0.06060 and the adjacent maximum-entropy chain 0.06030. There is no demonstrated improvement in weather accuracy.

An exploratory diagnostic after opening the test data found all available cloud readings are multiples of one eighth. Forecast cloud fractions are effectively continuous. Over the 4,791 hard cloud cases with complete observations, rounding the forecast to the nearest eighth before thresholding raises the mean ensemble probability from 29.44% to 40.57%. The observed frequency is 68.50%. The scale difference alone does not close the gap. This exercise cannot distinguish model error, station selection, recording practices or representativeness of forecasts at nearby grid points. The primary thresholds remain unchanged.

## Validation and sources

- The decision calculation uses member frequencies only. Oracle path risk and observed weather are opened after inference. The C++ program uses integer capacities, and asserts equality of the four reduced computations with a full max-flow implementation on every case. The evaluation checks inclusion of raw empirical risk and agreement of all invariant labels. On one case per station and variable, preferring ambiguous cases, 366 checks per year compare with a separate run-mass LP and an independent solver interface for the adjacent LP. Small path enumerations check the LP formulations. The 1,045,777 observed pairs of matching lead times across consecutive issue dates all agreed within 1e-6.
- The [block file](results/weather/test/blocks.csv) uses 4,000 circular moving-block bootstrap draws resampling issue dates and keeping all stations and events together. The main block length is 14 days. The retention intervals for 7 and 28 days both round to approximately 99.3–99.7%. These describe resampling variability under the chosen temporal dependence model. They do not measure exposure to a new forecasting model, unseen region or a different year.
- [Held-out summary](results/weather/test/summary.csv), [balanced summary](results/weather/test/balanced.csv), [outcomes](results/weather/test/outcomes.csv), [coverage](results/weather/test/coverage.csv), [calibration](results/weather/test/calibration.csv), [coding checks](results/weather/test/coding_diagnostic.csv), [development data](results/weather/dev/summary.csv) and [input manifest](results/eupp_checksums.tsv).
- Data from [Demaeyer et al. (2023)](https://doi.org/10.5194/essd-15-2635-2023) and [Bhend et al.](https://doi.org/10.5281/zenodo.7708362). Forecasts © ECMWF 2021, CC BY 4.0. Observations from RMIB, Météo-France, ZAMG, KNMI and DWD, via the [official EUPPBench catalogue](https://github.com/EUPP-benchmark/intake-eumetnet-postprocessing-benchmark/blob/73e53b0ccdd2d33927a508e8df071f0d5936e0f4/DATA_LICENSE). Only derived summary statistics are included. The software simulates a restricted forecast interface over the downloaded public ensembles.

