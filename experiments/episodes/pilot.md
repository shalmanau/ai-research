# E1 pilot decisions

On 10 development datasets, 960 contexts and 2,880 threshold cases, local repair followed by maximum-entropy completion lost to AskTwice on longest-run RPS by 2.18% and won on three sources. The performance hypothesis is **rejected**. A four-step memory improves over the adjacent chain on average, but also loses to AskTwice. A new accuracy claim would require a distinct mechanism, a new prospective test and fresh data.

The partial-identification gate passed. At run length four, the mean width of the sharp interval with all repaired extrema is 0.03176. With adjacent information it is 0.25183. With a 0.2 decision threshold, 96.74% vs 74.72% of cases have an invariant action. Of the 25.28% ambiguous under adjacent information, 87.09% become invariant. The interval quantifies uncertainty about dependence, conditional on the supplied moments. It says nothing about whether an estimated moment is correct for a specific future.

The simplest interpretation could be wrong. The raw heads are often mutually incompatible. Local repair alters 68.36% of nonsingleton entries by >1e-6, on average 0.00654 per entry, with a mean within-case maximum adjustment 0.04628. Local clipping can create structural zeros. Test alternatives and partial moment sets before drawing conclusions. All performance metrics and identification endpoints above were set before scoring.

Software checks include 140 combinations of horizon 2–8, distribution type and target duration against an exhaustive path LP, capped-memory consistency on the same small universes and a finite nonidentification witness. An independent implementation remains needed.

- [Source scores](results/per_source.csv) and [geometric means](results/macro_geometric.csv)
- [Conditional identification](results/bounds_by_source.csv)
- [Seed and threshold results](results/per_seed.csv)
