# Blind review checks and prior art

I recorded the hand derivations in commits 012cc48 and b80d747 before running the exhaustive checks. The later observation that the third individual inequality is redundant was added after the initial brute-force checks. No parent implementation or peer solution was read.

Run `python review/e78/brute.py` and `python review/e78/codec.py` with ordinary Python 3.12. Numerical code is integer-only. All checks passed.

* Enumerated 315,530 underlying multisets for H≤5, all k and R≤4, checking the reachable image at each T. The checker reads counts directly from strings and compares upper thresholds without using constructed potentials.
* Solved 72,576 independent difference systems using all pair constraints for n≤6, k≤n, R≤6 and every T. This checks the proposed individual criterion against the full integer feasibility system.
* Enumerated 791,386 (table,k) pairs through n=10 with k≤n. Every Catalan count, common cutoff threshold and per-table cutoff threshold agreed. Values k≥n−1 already saturate the formulas.
* Checked 52,362 independent Dyck rank/unrank and minimum count release round-trips through n=8 and k≤n.

[Defant and Hopkins (2021)](https://arxiv.org/abs/2101.02329), in their type A conventions, explicitly identify the positive root poset with intervals under containment. Our [a,b] maps to [a+1,b+2]. Catalan enumeration of its antichains is classical. [Dermenjian and Tzanaki (2023)](https://arxiv.org/abs/2309.01725) also use path representations to count such antichains. The elementary Dyck ranking implementation and general reduction of integer difference systems to shortest paths are standard.

Crossref related titles include [Interval Order Representation via Shortest Paths](https://doi.org/10.1007/978-3-540-79128-7_17), [Review of reliability bounds for consecutive-k-out-of-n systems](https://doi.org/10.1109/NANO.2014.6968048) and [New improved bounds for reliability of consecutive-k-out-of-n systems](https://doi.org/10.1017/S0021900200018362). These are index records only. The searches did not establish priority on the fixed-threshold empirical recoding problem. Potentially distinctive parts are realizing every upper set under the run constraints and the exact universal budgets, especially the different per-table remapping convention.
