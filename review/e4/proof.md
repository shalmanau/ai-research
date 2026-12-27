# Independent sharpness arguments

Let \(X_0,\dots,X_{H-1}\) be binary. A hit means there is a contiguous all-one interval of length \(k\), where \(1\le k\le H\). The distribution of \(X\) is arbitrary. Compatible query answers need not come from a Markov process. In the first two sections the total mass is one.

## B with exact answers

Write \(N=H-k+1\), \(Y_i=\mathbf1\{X_i=\cdots=X_{i+k-1}=1\}\). The \(k\)- and \(k+1\)-window answers are \(w_i=P(Y_i=1)\) and \(v_i=P(Y_i=Y_{i+1}=1)\). Define \(v_{-1}=0\), \(s_i=w_i-v_{i-1}\), \(L=\min(N,k+1)\), and

\[
 D(a,b)=w_a+\sum_{j=a+1}^{b}s_j,\qquad
 M=\max_{0\le a\le N-L}D(a,a+L-1).
\]

**Claim.** The exact set of compatible hit probabilities is
\[
 [M,\ U],\qquad U=\min\{1,\sum_{i=0}^{N-1}s_i\}.
\]
Compatibility itself is equivalent to \(0\le w_i\le1,\ 0\le v_i\le\min(w_i,w_{i+1}),\ M\le1\). This result uses no singleton constraints on the original sequence.

**Proof.** Two active \(Y\) entries at distance at most \(k\) force all intervening entries to be active. Their two length-\(k\) windows in \(X\) have a contiguous union. Conversely, if consecutive one-runs in \(Y\) have at least \(k\) zeros between them, replace each half-open run \([a,b)\) by the one-run \([a,b+k-1)\) in \(X\), filling everything else with zeros. These runs are separated by at least one zero. The resulting sequence realizes \(Y\) exactly.

A block \([a,b]\) of at most \(L\) positions in \(Y\) can therefore intersect at most one one-run. The event that the block is touched is the disjoint union of being active at \(a\) and starting a run at one of \(a+1,\dots,b\). Its mass is \(D(a,b)\). This proves the lower bound. The expected number of runs is \(\sum s_i\), proving the upper bound. Extending an admissible block on the left increases its mass by \(w_{a-1}-v_{a-1}\ge0\), so shorter blocks cannot increase \(M\).

For lower sharpness use a divisible population of mass \(M\) and leave mass \(1-M\) always inactive. At time \(i\), retain mass \(v_{i-1}\) of the preceding active population and start mass \(s_i\) outside every active set from the preceding \(k\) positions. At \(i=0\) the preceding sets are empty. This is feasible because the excluded union plus \(s_i\) has mass \(D(\max(0,i-k),i)\le M\). This scheduling rule realizes \(w,v\), respects every required gap and touches exactly \(M\) distinct mass. For upper sharpness use the whole population and prioritize never-used mass before recycling eligible mass. Every never-used portion is eligible. The final union has mass \(U\). Arbitrary intermediate points follow by convex mixing. All steps can use whole members when the initial masses are multiples of \(1/m\). ∎

Each individual query in B can matter. If \(w_i\) is omitted, the all-zero sequence and the sequence with just the \(i\)th qualifying window give identical remaining queries and different hit probabilities. If \(v_i\) is omitted, compare equal mixtures of two isolated adjacent windows with the mixture of their joined window and the all-zero path. Both laws have \(w_i=w_{i+1}=1/2\) and zero other \(w\)'s, but hit probabilities one and one half. This establishes irredundancy within B. It does not show optimality over arbitrary query families.

## All longer one-interval queries give exactly the same bounds

Fix any compatible answers for every all-one window of length at least \(k\). Take the expected masses of maximal one-runs in \(Y\) from a realizing law. Preserve these masses exactly. Regard each run \([a,b)\) as divisible jobs occupying half-open time \([a,b+k)\), including the required gap. The mass of jobs occupying slot \(i\) is the probability that at least one of the slots \(\max(0,i-k),\ldots,i\) in \(Y\) is active. The equality uses the disjointness of simultaneous jobs on a path. Thus the peak occupied mass is \(M\), including the final cooldown region where occupancy can only decrease.

Assign jobs in ascending start-time order to available portions of the population. A pool of size \(M\) is sufficient by the peak bound. A pool of size one with preference for never-used portions reaches \(U\), since the total job mass is \(\sum s_i\). Expansion into \(X\) preserves the expected masses of every maximal one-run of length at least \(k\). The probability of any given all-one interval of length at least \(k\) is the sum of those masses over runs containing it. Both endpoints therefore satisfy all the longer-window constraints.

The qualification on length matters. At \(k=2\), the equal mixture of 110100 and 001011 gives B interval \([1/2,1]\). All one-window lengths constrain the interval to \([1,1]\). The equal mixture of 11011 and 00000 has B and all-one intervals \([1/2,1]\), while C gives \([1/2,1/2]\). These and the following examples were checked against unrestricted path LPs in direct.json.

A and B are incomparable. At \(k=4\), equal mixtures of 111101111 and 000010000 give A exactly \(1/2\) and B interval \([1/2,1]\). Equal mixtures of 1111010000 and 0000101111 give A exactly one with the same B interval. Conversely, B obviously determines a single length-\(k\) event at \(H=k\). For \(H=k=3\), adjacent independent fair bits allow the all-one mass to vary between zero and \(1/4\).

## A by first-hit occupation

Now scale masses to total \(m\). Let \(c_{ab,t}\) denote the given mass of transitions from bit \(a\) to \(b\) entering time \(t\), with a synthetic zero before time zero. These capacities are determined by singleton and adjacent one probabilities. In adjacent.py the variable \(x_{tj}\) is the mass entering a sequence of exactly \(j\) trailing ones without a previous hit. The value \(j=k\) records a first hit. Set out-of-range variables to zero and define
\[
 P_t=\sum_{1\le j<k}x_{t-1,j},\qquad D_t=\sum_{u<t}x_{u,k}.
\]
The four transitions from previously unhit paths have masses
\[
 f_{01}=x_{t,1},\quad f_{00}=m-D_t-P_t-x_{t,1},\quad
 f_{11}=\sum_{j=2}^k x_{t,j},\quad f_{10}=P_t-f_{11}.
\]
Impose \(0\le f_{ab}\le c_{ab,t}\), \(x\ge0\), and \(x_{t,j}\le x_{t-1,j-1}\) for \(j\ge2\). These suffice. Every active age extends by its indicated mass or resets to zero. The residual transition table routes the already-hit population by its last bit. Its row sums match this population because the previous column sums are fixed. Every resulting flow decomposes into trajectories and every compatible law gives such a flow. Minimize and maximize \(\sum_t x_{t,k}\).

### Independent lower certificate

Find the largest possible mass \(\lambda\) of non-hitting paths under the edge capacities. Any such subflow can be completed using the complementary ordinary binary edge flow. Let \(S_t,E_t\) count cumulative starts of one-runs and transitions out of them in the subflow, with \(S_{-1}=E_{-1}=0\). Its transition table is
\[
 f_{01}=S_t-S_{t-1},\quad f_{10}=E_t-E_{t-1},\quad
 f_{11}=S_{t-1}-E_t,\quad f_{00}=\lambda+E_{t-1}-S_t.
\]
Place all four entries between zero and their capacities, and require \(S_{t-k+1}\le E_t\) whenever \(t\ge k-1\). These inequalities are necessary. They suffice because one can end the oldest active one-runs first. All starts through \(t-k+1\) will then have ended by \(t\). No path can reach age \(k\).

With fixed \(\lambda\) these are difference constraints, feasible exactly when the corresponding directed graph has no negative cycle. Each simple cycle has weight \(a-b\lambda\) with integer \(a,b\) and \(b\le H\), because at most \(H\) edges have coefficient minus one. For integer capacities, if the optimal value exceeded an integer \(\ell\), it would be at least \(\ell+1/H\). The certificate tests feasibility at the largest admissible integer and infeasibility at that integer plus \(1/(H+1)\), except at the total mass. The lower endpoint is \(m-\lambda\). This certifies the present data without claiming universal integrality.

### Independent upper LP

Mark any one length-\(k\) all-one block on each selected hitting path. Let \(h_i\) be mass marked at start \(i\), and \(g_{ab,t}\) nonnegative prefix flow up to and including marker starts. Terminate each marked prefix in bit one, impose ordinary bitwise conservation elsewhere and give no terminal outlet except a marker. Reserve \(h_i\) on each 11 edge entering times \(i+1,\ldots,i+k-1\). Total usage including reservations is bounded by the original capacities. Maximize \(\sum h_i\). Every hitting path permits a mark. Conversely, extend the selected prefixes along the reserved edges. The residual flow exactly accommodates the marked suffixes and the unused paths starting at time zero. Thus this LP has the same upper endpoint even though the chosen block may follow an earlier hit.

## C by maximal runs

The expected mass of each maximal \(b\)-run \([i,j)\) is
\[
 q_b(i,j)-q_b(i-1,j)-q_b(i,j+1)+q_b(i-1,j+1)
\]
for half-open queries with out-of-range terms zero. The inverse sums run masses over containing intervals. Every path corresponds to one alternating run flow, each edge advancing from \((i,b)\) to \((j,1-b)\). Run masses give fixed nonnegative edge capacities and a complete source-to-sink flow. Delete the edges corresponding to qualifying one-runs and maximize a non-hitting flow. Subtracting that value from \(m\) gives the lower bound because the complement can be decomposed into valid paths. For the upper endpoint, terminate each qualifying edge at a new sink, retaining only earlier non-qualifying edges. The maximal first-hit prefix flow can be completed through the remaining edge capacities. This is the OR-Quant construction suggested by the investigator, attributed to Ma et al. (2022), DOI 10.1089/cmb.2021.0444. The present argument specializes it to binary run paths.

## Scope of verification

The B formula was given as a conjecture in the brief. The review reconstructed its proof, developed independent LPs and checked a stronger statement for all longer one-intervals. The separate box-theorem.md addresses uncertain answers. No priority determination was made in this blinded replication.
