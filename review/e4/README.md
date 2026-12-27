# Blind E4 replication and an uncertainty extension

This review used the problem specification and raw public EUPPBench station Zarr chunks only. No investigator code, aggregate answer, forecast reader or plotted output was inspected. The brief supplied a conjectured formula for B and suggested the graph approach to C. Independent work included the proof, two distinct approaches to each A endpoint, a new reader, direct probability LPs, an alternate C implementation, and an extension to uncertain answers. The local protocol commit was c424870. Secondary checks were decided after the primary results and are labeled as such. Matching to the original output must be done by the investigator.

## Main result

The 2018 cohort contains 122 stations in five countries, 365 daily initializations and three binary predicates per station-date. Each record contains 51 trajectories at leads 6 through 120 hours. An event means four consecutive exceedances within the 20 sampled leads. Four samples span 18 elapsed hours between the first and fourth observation. They give no guarantee of uninterrupted conditions between samples. A fixed decision triggers at ensemble risk at least 0.2. A decision is resolved if all compatible path laws are on the same side of this threshold.

| Predicate | Records | Unresolved by A | Resolved by B among these | Resolved by C among these | B/C | Mean width A | Mean width B | Mean width C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Temperature below 273.15 K | 44,530 | 315 | 269 | 272 | 98.90% | .13869 | .02316 | .02266 |
| Temperature above 291.15 K | 44,530 | 897 | 789 | 791 | 99.75% | .24115 | .03377 | .03364 |
| Cloud cover at least 7/8 | 44,530 | 12,885 | 11,396 | 11,454 | 99.49% | .53707 | .07880 | .07729 |
| **All** | **133,590** | **14,097** | **12,454** | **12,517** | **99.4967%** | **.50934** | **.07470** | **.07329** |

Widths are averaged over the A-unresolved subset in each row. The three information sets differ.

- A uses 20 singleton probabilities and 19 adjacent 11 probabilities, equivalent to all adjacent joint laws.
- B uses 17 all-one probabilities for length four and 16 for length five. It resolves 88.35% of the A-unresolved records.
- C uses all 420 contiguous same-bit answers, a redundant representation. It gains 63 decisions over B for these records. This comparison counts answers, without assigning estimation cost, communication overhead or error tolerance.

The country and event cross-tabs are in [intervals.csv](intervals.csv). The 99.4967% statistic compares two counts of resolved *ensemble decisions*. Interpretation as forecast accuracy would be incorrect. B loses no A-resolved decision here across any of the 51 nontrivial integer boundaries, but [counterexamples](direct.json) show A and B are incomparable in general. Cloud cover accounts for 91.4% of A ambiguity. Excluding one calendar month at a time gives ratios of 99.439% to 99.527%. Over all integer boundaries the ratio ranges from 96.70% to 100%, and B's absolute resolution rate among A-ambiguous records from 49.47% to 100%.

## Falsification and diagnostics

- All 400,770 intervals contain the member frequency. Every C interval nests inside A and B. Classification is unchanged at count tolerance 1e-10 versus 1e-7.
- The reduced age LP solved 156,908 endpoint programs over 78,454 distinct signatures, including rounded-threshold checks. Its largest primal violation was 1.22e-13 in count units. Every A lower endpoint has an independent integer certificate by difference constraints. Every A upper endpoint matched a second marked-prefix LP within 2.14e-14.
- Every B endpoint has a constructed 51-member witness preserving all maximal one-runs of length at least four in aggregate. Fixing every longer one-window answer never tightens the interval. This has a separate [proof](proof.md). The same statement can fail when shorter one-intervals or zero-intervals are added.
- All same-bit interval counts recovered the maximal-run counts by inclusion–exclusion. The independent integer maximum-flow and direct LP checks of C agreed.
- Direct path LPs checked 5,863 cases per method over 55 horizon/threshold pairs through horizon ten. This includes all unordered pairs of binary paths through horizon five and at horizon six with k=4. In all, 24,312 LP solves were used after deduplication.
- On 303 full-horizon weather cases, including all 63 extra C decisions, the B and all-longer results matched LPs scanning the entire 1,048,576-string support and compressing by 2,452 distinct window patterns. For C, 225 cases used all 420 interval rows on paths supported by positive maximal runs. Another 78 cases, including 15 extra C decisions, used equivalent sparse maximal-run equalities over as many as 118,408 paths. All agreed. See [direct.json](direct.json), [extra_c.json](extra_c.json) and [certify.json](certify.json).

## Observations challenge a stronger safety interpretation

The exact result conditions on empirical ensemble probabilities. The corresponding physical readings are incomplete and frequently disagree with those probabilities. Complete observations exist for 101,846 records, including 5,944 A-unresolved records. In the latter group the observed hit frequency was 62.79% versus mean ensemble probability 28.50%.

In the **4,730 B-low decisions among A-unresolved records**, complete observations give 1,082 hits out of 2,007, or 53.91%. Including partial records, 1,368 hits are already forced by the available readings. Even filling every missing reading with a non-exceedance leaves at least **28.92%** hits. The mean B upper endpoint across all 4,730 was **13.27%**.

| Predicate among these B-low records | Count | Known hits | Lower possible observed rate | Upper possible observed rate | Mean B upper bound |
|---|---:|---:|---:|---:|---:|
| Freezing | 74 | 28 | 37.84% | 43.24% | 17.94% |
| Warm | 308 | 89 | 28.90% | 31.49% | 16.18% |
| Cloud | 4,348 | 1,251 | 28.77% | 80.82% | 12.99% |

These are finite-sample missing-data bounds, without independence assumptions. Repeated stations, overlapping valid times and synoptic conditions prevent interpreting the records as independent trials. Observed cloud values occupy nine discrete eighths, unlike the forecast inputs. Changing the observation criterion to strictly above 7/8 lowers the pooled minimum to 17.61%. This diagnostic changes the event definition and leaves forecast selection fixed. No inference about calibrated future risk follows. See [outcomes.csv](outcomes.csv), [partial.csv](partial.csv), and [cloud_values.csv](cloud_values.csv).

## Exploratory result for uncertain answers

The [box theorem](box-theorem.md) gives sharp endpoints and feasibility for **arbitrary coordinate intervals** on the two B query families. The proof uses a two-row planar difference graph, uncrossing of shortest paths and a sliding product of 2-by-2 max-plus matrices. Runtime is linear in the number of window starts. Unobserved queries may span the whole probability range. The [Python implementation](box.py) returns both endpoints or an infeasibility indicator. An independent, slower [witness extractor](witness.py) constructs equally weighted paths for any integer risk count in the interval.

| Uncertainty model on the fixed 14,097 records | Invariant low | Invariant high | Total invariant | Fraction of exact B decisions retained |
|---|---:|---:|---:|---:|
| Exact B | 4,730 | 7,724 | 12,454 | 100% |
| Each coordinate ±1/51 | 0 | 4,526 | 4,526 | 36.34% |
| Each coordinate ±2/51 | 0 | 2,864 | 2,864 | 23.00% |
| One full trajectory replaceable | 3,994 | 6,906 | 10,900 | 87.52% |
| Two full trajectories replaceable | 3,340 | 6,146 | 9,486 | 76.17% |

With coordinatewise tolerance δ, one can put δ mass on each isolated qualifying window until no untouched mass remains. The upper endpoint is therefore at least min(1, U + 17δ) here. At δ=1/51 every below-threshold decision must disappear. Whole-trajectory replacement instead constrains how query errors covary. Each model refers to some ensemble compatible with the answers. Neither is a statistical confidence set. See [robust.csv](robust.csv) and [dependence.csv](dependence.csv).

The formula passed 2,700 direct full-path LP tests through horizon nine with 450 infeasible boxes, 4,096 comparisons of linear and blockwise recurrences, and 400,770 decision comparisons with a graph solver on weather records. The integer witness extractor verified 5,168 small synthetic witnesses and 1,344 weather-derived witnesses. A further 1,570 immediately adjacent out-of-range counts were rejected. A synthetic CPU timing illustration in [box_bench.csv](box_bench.csv) compares Python's max-plus queue and one SciPy Bellman–Ford decision. At 4,096 window starts the medians were 14.5 ms and 1.50 s over seven inputs. This is a check of implementation scaling. The generic graph routine has no claim to being the fastest alternative. The theory extension requires independent mathematical review and a prior-art search.

## Data checks and limitations

The independent reader uses [EUPPBench v1.0](https://doi.org/10.5194/essd-15-2635-2023) Zarr v2 metadata and raw chunks. It matches station IDs by country, verifies equal member weights and checks the declared step grid. Eight cached time positions per store matched the daily calendar. Interior time coordinates outside those sampled chunks were unavailable. Across 1,613,760 comparisons of overlapping measured bits from successive issues, no mismatch was found. All forecast records were complete. Austria had no station cloud field. Observation units were inferred from numerical ranges and discretization because their Zarr attributes lack units. Some 11,642 forecast cloud values were slightly above one. The exceedance classification was unaffected.

Comparisons use float64 after reading forecast floats. Repeating threshold comparisons with float32 scalars changed nine forecast bits across nine records. One raw frequency and one set of endpoints changed, with zero changes in decision labels. Full digests, counts and tolerances are recorded in [audit.json](audit.json), [reader.py](reader.py), and the [protocol](protocol.md).

## Reproduction

The directory contains no original arrays or member trajectories. Supply the ten cached station stores under EUPPBENCH_ROOT, or use the local default path in reader.py. The checks expect the two forecast and observation Zarr families for Austria, Belgium, France, Germany and the Netherlands, their consolidated metadata, station chunks, leads, member IDs, the eight time indices in reader.py and temperature and cloud data chunks where available.

Use Python 3.12.14 with [requirements.txt](requirements.txt) and a C++17 compiler. The original run used g++ 14.2.0, single-threaded BLAS and one CPU. Run the following in this directory with assertions enabled.

```sh
python smoke.py
make PYTHON=python all
make PYTHON=python verify
make PYTHON=python secondary
sha256sum -c aggregates.sha256
```

The smoke test needs only NumPy. The primary step decodes the stores, computes A, constructs B witnesses and solves C. The next steps check direct path LPs and perform the additional analyses. Timing fields vary by machine, and floating-point text may vary with solver versions. Path LPs dominate the verification cost. Aggregate logs were saved separately. The review did not examine other investigator files or establish priority over published work.
