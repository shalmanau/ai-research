# E3 blind mathematical audit

Do not read any lead code/proof, use only these definitions and hypothesized answer. Try to break it, including small H, k=2, boundaries. Record independent code + refutation attempts as review/e3 in your own repo. No deadlines beyond your assigned time. No novelty assessment needed.

In a string of H binary variables indexed 0,...,H-1, arbitrary joint law, take the target event E that some k consecutive bits equal 1, 2 <= k <= H. Given every singleton P(X_i=1) for free and EXACT FEASIBLE q^b_{i,j}=P(X_i=...=X_j=b) for selected contiguous inclusive intervals with i<j, b in {0,1}, define the sharp range of P(E) over ALL joint laws agreeing with these observations. The desired range is the one obtained with all exact moments for both b on all intervals. The question is whether a fixed subset of interval queries suffices to compute both exact endpoints for EVERY feasible input. At length 2, the q^1 and q^0 are equivalent given singleton probabilities, represent that question by q^1 only.

Claim for audit: following fixed list is both sufficient and individually necessary (delete one coordinate and there exist two feasible moment vectors differing there alone after pair-equivalence with endpoints differing by at least 1/3).
1) Always retain q^1 of lengths k and k+1 where present.
2) If H>2k retain additionally q^0 for every interval [i,j] inside [k-1, H-k], of length >=2, using the q^1 representative for 2.
3) If H>2k retain additionally q^1 for every interval inside [k,H-k-1], length >=2 and <k.
Use the union. No other queries necessary. No distribution or Markov assumption or consistency across thresholds.
Computational checks on all 2^h paths and/or own analytic proof are appreciated. Look especially for hidden sufficiency or necessity gaps. If a counterexample seems likely, save exact instance.
