# A shorter proof that handles the endpoint-only exception

This argument was developed after the PI confirmed the constants and flagged Doerr (2000). It proves an upper bound with a distinction between constraints that must hold exactly and coordinates whose errors are measured. No general novelty is claimed for the cycle argument.

Let x be any real potential vector obeying an arbitrary collection of integer difference constraints x_v−x_u≤b_{uv}. Let T specify ordered pairs whose differences should be released to tolerance d. Include one directed arc per constraint and both orientations for each pair in T. Count the largest number L of **measured arcs** in any simple directed cycle of this multigraph, distinguishing parallel measured and constraint arcs. Assume T is nonempty with distinct endpoints, hence L≥2.

An integer potential y obeying every original constraint and |(y_v−y_u)−(x_v−x_u)|≤d for all pairs in T exists whenever d≥1−1/L. Assign each constraint arc its given integer length b_{uv}, and each measured arc length floor(x_v−x_u+d). Their excess over x_v−x_u is nonnegative on a constraint arc and strictly larger than −(1−d) on a measured arc. A simple cycle with r>0 measured arcs therefore has integer length strictly greater than −r(1−d)≥−1. Every other cycle is nonnegative too. Shortest path potentials now work, translating the origin to zero. This argument bounds existence without requiring one to find a longest cycle in general graphs. Explicit algorithms in the main derivation remain faster.

In the run setting, the target pairs S_j−E_{i−1} for i≤j cover **all endpoint formulas** by clipping and maxima. Adding the measured v pairs gives 2n potential vertices and a Hamiltonian measured cycle, so L=2n. Without v, the measured graph has two leaves for n≥2, namely S_0 and E_{n−2}. For n≥3 no constraint arc directly joins these leaves. A simple cycle with at least three vertices that visits both leaves must include at least two unmeasured arcs. One visiting only one leaf must include at least one such arc, and one omitting both has at most 2n−2 vertices. Consequently L≤2n−2. Equality holds on the internal measured cycle E_{−1},S_1,E_0,S_2,E_1,…,S_{n−1},E_{−1} with alternating two-window and singleton-window pairs. For n=2 a single constraint arc from S_0 to E_0 suffices to complete the 3-measured-arc cycle through the two leaves, giving L=3. For n=1 the measured two-cycle gives L=2. The main derivation's lower witnesses are sharp, including under clipping and the occupancy constraint.

The same argument permits an arbitrary partial release of the adjacent intersections. Constraints still enforce feasibility. For any one particular input x the smallest possible d can be found by testing negativity of these difference graphs at the finitely many fractional breakpoints. Use this only as a computation of a sufficient target-difference guarantee when some sums are clipped. Preserving an unclipped difference can be stronger than preserving its clipped endpoint.

## Partial release corollary

Suppose sharp endpoints still matter for all subhorizons, but only a specified subset of the adjacent intersections v_i has error in the objective. Integers and feasibility remain required for every coordinate. For n≥3 let q count omitted intersections.

- If q=0, the previously proved factor is 1−1/(2n).
- If q≥2, the exact factor is 1−1/(2n−2) for every R≥2.
- If q=1, the factor is at most 1−1/(2n−1), and is exactly this for R≥3. For R=2 it is also exact if the missing intersection is at either end. The interior case for R=2 is classified below.

To prove the upper bounds, the arc count matters only for simple cycles of length ≥3. Measured incidence pairs all join a vertex S_j to E_i with i<j or to E_j if v_j is measured. For any cut after index t, split off the equally sized sets S_0,…,S_t and E_{−1},…,E_{t−1}. In a Hamiltonian cycle consisting only of bipartite pairs, the number of edges from the first S set to the outside must equal the number from the first E set to the outside by degree counting. Both must be positive by connectivity. The only possible incident edge of the first S set crossing this cut, even allowing the original integer constraints as undirected edges between opposite types, is S_t to E_t. Thus all n−1 same-index pairs must be used. Omitting q of these from the measured pairs forces at least q unmeasured arcs. A Hamiltonian cycle with exactly one unmeasured arc cannot use a same-type pair because it would have an odd number of type changes. A shorter cycle with 2n−1 measured arcs and no unmeasured arc is impossible by bipartiteness. These observations yield the upper bounds. The endpoint-only witness supplies equality for q≥2.

For exactly one omitted v_t, take d=1/(2n−1). On the R-scaled domain set each w_i=1+d, each measured v_i=1−d and v_t=0. This bank is feasible for R≥3 since its last S is 3−d. Any integer approximation with error strictly less than 1−d must report all measured w and v as one. Its unmeasured v_t is nonnegative, so its full upper cannot exceed two, a contradiction. When t=0 one may instead take w_0=d, reducing the last S, and also the forced released upper, by exactly one. This proves sharpness for R≥2. Reflection handles t=n−2.

## Completion for R=2 with exactly one omitted interior v

A subsequent analysis of directed cycles resolves the remaining case. Index the omitted v_t by 0≤t≤n−2. When 0<t<n−2 and R=2, the factor is **1−1/(2n−1)** precisely if either

- k=1 and t is 1 or n−3, or
- n=4 and k=2, necessarily with t=1.

Every other interior omission for R=2 has the smaller factor **1−1/(2n−2)**. The actual probability error is the factor divided by R. The following proof uses scaled mass units.

### Why only one type of obstruction needs checking

Fix d=1−1/(2n−2). Build the measured graph with a target pair S_j−E_i whenever −1≤i<j≤n−1 and S_j−E_i<2. If S_j−E_i≥2 instead enforce the original upper endpoint by the hard constraint E'_i−S'_j≤−2. This suffices for all upper endpoints. It also suffices for every lower endpoint because every summand of a lower endpoint is an unclipped short-window value or equals two by feasibility. Keep the requested v pairs as measured and all original integer constraints as hard. Shortest path feasibility now proves an endpoint error at most d whenever no negative cycle exists.

A simple negative cycle must have m=2n−1 measured arcs and one hard arc. It is Hamiltonian by bipartiteness, and the cut argument above forces the missing adjacent pair as the hard arc, oriented S_t→E_t by nonnegativity. The extra hard arcs for clipped upper endpoints all join S_j with E_i for i<j, so they cannot replace a required adjacent pair.

For a measured arc let f_e be the fractional part of its true directed difference. Put δ=1/(m−1). If any f_e≥δ, that arc has positive rounding slack and all remaining measured arcs together contribute strictly more than −1, contradicting a negative integer cycle. Thus all f_e<δ, and the total length of the cycle equals v_t−Σ f_e. Hence Σ f_e=1+v_t. Each f_e is strictly larger than v_t because any m−1 of them sum to less than one.

We may now take every measured f_e equal to h=1/m while setting v_t=0, preserving each measured arc's integer part and the total cycle sum of true differences, which remains zero. This change preserves every integer difference constraint the original potentials satisfied. Indeed, along a path around the cycle between distinct vertices other than the two ends of the hard arc, the sum of fractional parts, subtracting v_t if the hard arc is traversed, lies strictly between zero and one both before and after the change. The ceiling of each such potential difference is therefore unchanged. The two ends of the hard arc become equal, also respecting every prior integer bound. Translate the potential at E_{−1} back to zero. Consequently, to exclude a negative cycle it suffices to exclude this equally spaced construction subject to S_j−E_i≤2 for every measured interval pair used on that cycle.

### Which equally spaced constructions fit

Write a plus at i when the Hamiltonian cycle traverses S_i→E_i, and a minus for E_i→S_i. In particular t is a plus. The cycle follows E_{−1}, then all plus pairs in increasing index order, then S_{n−1}, then all minus pairs in decreasing order, then E_{−1}. To see this, each non-pair edge connects E_i to S_j with i<j. At the end of a plus pair the next vertex must be a larger S, which must continue on its own plus pair unless terminal. Reverse the argument for the minus chain.

The fractional parts of S and E increase along the plus chain, with the single equality at t. All are below the fractional parts on the minus chain, which decrease in **index** order. Put T_i=floor(S_i), U_i=floor(E_i). Monotonicity then forces both integer parts to increase by at least one immediately after any minus index, including before the terminal. At an ordinary plus index T_i≥U_i+1. At t, T_t=U_t.

Take successive plus indices p<q and allow p=−1 to denote the origin. The measured arc E_p→S_q forces T_q≤U_p+1 since its fractional part is positive and its value is at most two. If q<t is ordinary, no minus may intervene, since any such step forces U_q≥U_p+1 and hence T_q≥U_p+2. If q=t, preceding intervening minuses still number at most one. Moreover, if p is an ordinary plus, even one intervening minus would give T_t≥T_p+1≥U_p+2. Therefore any minus before t must be index zero, with t=1. Time reversal, swapping starts and ends by differences from the final total, gives the symmetric statement after t. A minus after t must be index n−2 with t=n−3. Time reversal preserves the sign of each adjacent pair if the directed cycle is reversed as well.

At least one minus is necessary. Otherwise T_0≥1 and the ordinary plus immediately after t forces T_{t+1}≥U_t+1=T_t+1≥2. Thus S_{n−1}>2, violating the closing measured interval pair to E_{−1}. Reflect if necessary so there is a minus at zero and t=1. If n≥5, index two is an ordinary plus, giving S_2>2 since T_1≥1. For k≥2 the occupancy bound at index two already forbids this. For n=4 the only further possibility is minus, plus, minus. Here T_3≥2 because of the two minus steps, so k≥3 is impossible.

### Explicit exceptional witnesses

For k=1, t=1 and every n≥4, take h=1/(2n−1),

- S_0=1−h, E_0=1−2h, S_1=E_1=1+h.
- For 2≤i≤n−1 use S_i=2+(2i−2)h.
- For 2≤i≤n−2 use E_i=1+(2i−1)h. Set E_{n−1}=S_{n−1}.

These obey all occupancy inequalities. At i=2 the occupancy is 1+4h and for i≥3 it is 1+3h. The sign order is minus then all plus. In particular the closing measured interval S_{n−1}−E_0=2−h is below the clipping threshold. Every measured arc around that directed cycle has fractional part h. Reflection handles t=n−3.

For n=4,k=2,t=1 use 7S=(6,8,11,16) and 7E=(5,8,10,16) with signs minus, plus, minus. The peak occupancy is 11/7 and every measured interval on the cycle lies below two. In both exceptional constructions, strict error below 1−h forces every rounded measured directed difference to be at most its unrounded floor, including for clipped outputs because every target interval on the cycle is at most 2−h. The unmeasured hard arc has rounded difference at most zero. The floors sum to −1, impossible on a cycle. This proves sharpness.

Together with the n=1 and n=2 results this covers every subset of requested adjacent intersections when all subhorizon endpoints are required.

## Finite checks

Run `python check_partial.py` from this directory. The script constructs sharp witnesses for every omission subset at five k values with n≤6 for R=2, n≤5 for R=3 and n≤4 for R=4. It independently builds the set of all feasible integer releases by enumerating strings, comparing endpoint losses directly against 259,746 releases for 545 sharp targets. It also checks the graph algorithm on 1,635 random rational targets. For the one interior omission at R=2, it enumerates all 65,548 Hamiltonian sign choices in 179 configurations with 4≤n≤12 and k in {1,2,3,n−1}. Feasibility occurs in exactly the predicted configurations. The initial test incorrectly expected a unique orientation and stopped at n=4,k=1,t=1 where all three nontrivial orientations work. The corrected test checks existence, which is the theorem's claim. Both logs are retained.
