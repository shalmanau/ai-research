# A linear-time extension to imprecise queries

This extension arose during the blind E4 replication. It is a candidate theorem and algorithm for further independent review. The underlying exact-answers conjecture came from the problem statement. No literature priority is asserted.

## Statement

Let \(N=H-k+1\) and \(L=\min(N,k+1)\). As in proof.md, \(w_i\) is the probability of a length-\(k\) window of ones, and \(v_i\) the probability of the length-\((k+1)\) window starting at \(i\). Suppose we only know intervals
\[
 a_i\le w_i\le u_i,\qquad g_i\le v_i\le b_i.
\]
Intersect with \([0,1]\) first. Unqueried coordinates can be left at \([0,1]\). Write \(g_{-1}=g_{N-1}=0\) and define
\[
 \ell_i=\max(a_i,g_{i-1},g_i),\qquad h_i=\min(b_i,u_i,u_{i+1})\quad(0\le i<N-1).
\]
Reject if \(\ell_i>u_i\) or \(g_i>h_i\). For any block \([a,b]\), initialize \(p=0,q=\ell_b\). For \(t=b-1,\ldots,a\), update **in order**
\[
 p\ \gets\ \max(p,q-h_t),\qquad q\ \gets\ \max(q,p+\ell_t).
\]
Let \(R(a,b)\) be the final \(q\). Set
\[
 M_*=\max_{0\le a\le N-L}R(a,a+L-1),\qquad
 U_*=\min\{1,\sum_i u_i-\sum_i g_i\}.
\]
The box is feasible exactly when the local checks above pass and \(M_*\le1\). Whenever feasible, the **sharp** hit probability interval is \([M_*,U_*]\).

The same formulas apply to masses with total \(m\), replacing one by \(m\) throughout. Integer endpoints of the input boxes give integer extrema. The maximum in \(M_*\) is computable with \(O(N)\) arithmetic and \(O(L)\) auxiliary working space by sliding products, independent of \(k\) apart from the window size.

## Proof

### Cumulative starts and ends

Let \(S_i\) be the cumulative mass of starts of one-runs of the window indicator \(Y\) through slot \(i\). Let \(E_i\) be the cumulative mass of ends before slot \(i\), with \(E_0=0\). Then
\[
 w_i=S_i-E_i,\qquad v_i=S_i-E_{i+1}.
\]
The coordinatewise conditions \(0\le v_i\le\min(w_i,w_{i+1})\) are captured exactly by nonnegative query lower bounds and nondecreasing \(S,E\). The expected number of runs is \(S_{N-1}\). The mass of a block \([a,b]\) of length at most \(L\) is \(S_b-E_a\), conditional on compatibility. By the exact-answers argument, to realize a law of risk at most \(r\in[0,1]\), add
\[
 S_{a+L-1}-E_a\le r\qquad (0\le a\le N-L).
\]
All inequalities are translation invariant in the potentials. One may subtract \(E_0\) to normalize.

### Two-row graph and uncrossing

Write a constraint \(x_v-x_u\le c\) as an arc \(u\to v\) of weight \(c\). The basic graph before the risk constraints has two rows of vertices \(S_i,E_i\), with zero-weight leftward edges on each row. Between the rows it has vertical arcs \(E_i\to S_i\) and \(S_i\to E_i\) with weights \(u_i,-a_i\), and diagonal arcs \(E_{i+1}\to S_i\) and \(S_i\to E_{i+1}\) with weights \(b_i,-g_i\). No two distinct geometric edges cross. The effective bounds \(\ell_i,h_i\) may replace \(a_i,b_i\), since they are implied by monotonicity and the original upper and lower bounds.

This base graph has no negative cycle after the local checks. Indeed the assignment \(w_i=u_i,v_i=g_i\) obeys all base constraints and yields potentials by cumulative summation, ignoring risk. Denote the base shortest-path distance from \(S_b\) to \(E_a\) by \(d(b,a)\). For \(i<j\) and \(s<t\),
\[
 d(i,s)+d(j,t)\le d(i,t)+d(j,s).
\]
The two paths joining the crossed pairing must intersect in the planar strip. Their sources occur in increasing order on the upper boundary, and their destinations occur in decreasing order on the lower boundary. Swapping their tails at an intersection proves the inequality. Parallel reverse arcs along a common edge cause no problem, as both endpoints are shared vertices.

Each added risk arc goes from \(E_a\) to \(S_{a+L-1}\) with cost \(r\). A cycle using \(m'\) such arcs consists of those costs and base paths forming a permutation matching their upper endpoints to their lower endpoints. Repeated uncrossing shows its total cost is at least
\[
 \sum_a \bigl(r+d(a+L-1,a)\bigr),
\]
where the sum uses exactly the cycle's multiset of risk arcs. Each term corresponds to a closed walk using a single risk arc. Thus every cycle is nonnegative exactly when \(r\ge\max_a[-d(a+L-1,a)]\). This establishes sharpness, since a finite difference system has a solution if and only if it has no negative cycle. For completeness, if there is no such cycle, add a zero-cost super-source and take shortest distances as feasible potentials. Summation around any negative cycle proves the converse.

### Computing a base distance

For a fixed \(b\), denote proposed distances to \(S_t,E_t\) by \(P_t,Q_t\). Put \(P_b=0,Q_b=-\ell_b\). For \(t=b-1,\ldots,0\) set
\[
 P_t=\min(P_{t+1},Q_{t+1}+h_t),\qquad
 Q_t=\min(Q_{t+1},P_t-\ell_t).
\]
These values are costs of paths using only leftward, vertical downward and diagonal upward arcs. To see the remaining arcs cannot improve them, verify the difference inequalities. The recurrence implies \(P_t\le Q_t+u_t\) from \(h_t\le u_t\) and \(\ell_t\le u_t\). It also implies \(Q_{t+1}\le P_t-g_t\) from \(h_t\ge g_t\) and \(\ell_{t+1}\ge g_t\). On slots \(t\ge b\), extend the potential to the right by
\[
 Q_{t+1}=P_t-g_t,\qquad P_{t+1}=Q_{t+1}+u_{t+1}.
\]
This respects both monotonicities because \(P_t-Q_t\ge g_t\) and \(u_{t+1}\ge g_t\). The chosen assignments also satisfy the remaining upper and lower bounds. The resulting potential on the whole base graph is feasible, with source value zero. No path can have smaller cost than its destination potential. Hence \(d(b,a)=Q_a\), which is precisely the negative of the stated backward recurrence.

### Upper endpoint and intermediate values

The expected number of runs in any law cannot exceed \(\sum u_i-\sum g_i\). Choose \(w=u,v=g\), which satisfies the base constraints. If its total run mass is at most one, every block mass is at most one and the exact theorem realizes the upper endpoint. Otherwise interpolate its coordinates with any compatible answer from the lower construction until total run mass equals one. If the compatible answer already has expected run count at least one, it already permits risk one and no interpolation is needed. The interpolated point is feasible since all start increments are nonnegative, every block mass is bounded by the total, and the box is convex. The exact theorem realizes risk one. Convex mixing of endpoint laws attains the interval between them.

### Linear implementation

Use max-plus addition \(\max\) and multiplication \(+\). Set \(h_{N-1}=0\) for matrix construction. Define
\[
 T_i=\begin{pmatrix}0&-h_i\\ \ell_i&\max(0,\ell_i-h_i)\end{pmatrix}.
\]
The lower-left entry of \(T_a\otimes\cdots\otimes T_b\) is \(R(a,b)\), since the rightmost matrix acts on the column \((0,-\infty)\) first. The last cap in a block does not affect that column. An aggregate queue with two stacks maintains products of each length-\(L\) block in total \(O(N)\) operations. Store suffix products on the output stack and prefix products on the input stack. Each item enters, transfers and leaves at most once. The space \(O(L)\) refers to the sliding aggregation after effective bounds are available. The convenience implementation in box.py also materializes the inputs in \(O(N)\) space.

## Consequences for uncertainty

Under uniform independent count perturbations of at most \(\delta\) in probability units, the exact upper endpoint increases by at most \((2N-1)\delta\), and the lower endpoint decreases by at most \((2L-1)\delta\). This follows by applying the original linear sums at their extrema, accounting for \(L\) positive and \(L-1\) negative coefficients. Both constants are sharp for sufficiently small perturbations about an interior feasible point with \(w_i=w\), \(v_i=v\), \(0<v<w\) and \(Nw-(N-1)v<1\). For the upper endpoint increase all \(w_i\) and decrease all \(v_i\) by \(\delta\). For the lower endpoint reverse both perturbations.

For every feasible starting law, the perturbed upper endpoint is **at least** \(\min(1,U+N\delta)\). Begin with the exact upper witness. Move up to \(\delta\) non-hitting mass per index onto a sequence having just that isolated length-\(k\) window of ones. Stop when no non-hitting mass remains. Each move changes one \(w_i\) and leaves all \(v_i\) unchanged. In the 20-step, length-four example \(N=17\). A box of radius \(1/51\) already permits probability at least \(17/51\), so no low-risk decision at 0.2 can remain valid. This is a geometric consequence of independent coordinate uncertainty. It does not imply that changing one forecast member would cause such instability.

If the full path law instead lies within total variation \(\delta\) of some compatible law, the sharp interval is
\[
 [\max(0,M-\delta),\ \min(1,U+\delta)].
\]
The definition of total variation gives the inequality. Moving endpoint mass between an all-zero path and an all-one path, taking the moved mass from any available paths on the opposite side of the event, yields equality. For \(\delta=d/m\) and integral compatible records this is also exact under replacing at most \(d\) members of some compatible \(m\)-member ensemble, using the integral witnesses in proof.md. This narrower uncertainty model preserves dependence among the query errors.

These two formulations reflect different assumptions. A simultaneous statistical confidence region for an unknown physical law requires a sampling model and an independent coverage argument.

## Constructive integer certificate

Given integer query bounds, total count \(m\), and a proposed integer target \(r\in[0,m]\), add all lower-bound cap edges at weight \(r\) and a single edge \(S_{N-1}\to E_0\) of weight \(-r\). The latter enforces expected run count at least \(r\). Any realizing ensemble yields feasible potentials. Conversely, integral feasible potentials exist whenever there is no negative cycle because all edge weights are integers. They determine integer \(w,v\). In the exact scheduling proof use a pool of \(r\) members and always use fresh ones first. A peak occupancy no larger than \(r\) ensures feasibility, while total start count at least \(r\) ensures every member of that pool is touched. Expanding each active window into \(k\) ones yields an equal-weight ensemble. Thus every integer count in the sharp interval is achievable under these assumptions. The witness.py extractor uses the slower graph method to find the potential and check the returned trajectories.
