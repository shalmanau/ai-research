# Rounding, error amplification and the two-length interface

These results concern **only** the two families of probabilities in [the linear panel](adaptive.md). They allow these probabilities to be interval-valued, for example when a provider rounds before transmission. Adding singletons or other moments to the observation model could narrow the sharp range.

Let $n=H-k+1$, $w_i=q^1_{i,i+k-1}$ for $0\le i<n$, and $v_i=q^1_{i,i+k}$ for $0\le i<n-1$. Use $v_{-1}=v_{n-1}=0$. Define
$$
A_i=\sum_{s=0}^i (w_s-v_{s-1}),\qquad
B_i=\sum_{s=0}^i (w_s-v_s)
$$
and set both to zero at negative indices. These are the cumulative starts by $i$ and finishes by time $i+k-1$, respectively, counting only maximal one-runs of length at least $k$. The total $M=A_{n-1}=B_{n-1}$ is their expected count.

## Exact feasible region

**Theorem.** A collection of closed intervals for the entries of $w,v$ is feasible for some joint binary law if and only if there are potentials $A,B$ satisfying
$$
\begin{aligned}
A_i &\ge A_{i-1},\qquad B_i\ge B_{i-1},\qquad B_i\le A_i,\qquad A_{n-1}=B_{n-1},\\
A_i-B_{i-1}&\in [w_i^-,w_i^+],\qquad
A_i-B_i\in[v_i^-,v_i^+],\\
A_i-B_{i-k-1}&\le1,\qquad 0\le i<n,
\end{aligned}
$$
where the last $v$ interval is the point 0. For a feasible point table the sharp risk interval is
$$
[D,\ \min(1,M)],\qquad
D=\max_i (A_i-B_{i-k-1}).
$$

Necessity follows by counting. Finishes cannot outnumber starts at corresponding indices. Each difference $A_i-B_{i-k-1}$ is the total probability that a qualifying run covers position $i$ or ends just before it. Such events are mutually exclusive across qualifying runs in a string. Past $n-1$ there are no additional starts, so the load cannot increase.

For sufficiency, form start weights from the consecutive differences of $A$ and end weights from the consecutive differences of $B$. In order of increasing end index $j$, match the mass ending at $j+k-1$ to the earliest as yet unmatched starts. All matched starts must be at indices $i\le j$ because $B_j\le A_j$. Thus all intervals have length at least $k$. Total mass matches since the terminal potentials agree. With the extra one-slot gap on each job, the maximum load is $D\le1$. The interval coloring construction in [the linear panel](adaptive.md) yields valid binary strings. Their two families of probabilities are exactly the prescribed differences. That construction proves both sharp endpoints too.

## Computation and exact finite ensembles

All constraints with fixed right-hand sides have the form $z_a-z_b\le c$. Draw an arc from $b$ to $a$ of length $c$, merging equal nodes and using a common zero node for all negative indices. There are $O(n)$ vertices and arcs. A negative cycle proves infeasibility. Every vertex is reachable from zero, using upper bounds on $w_i$ and monotonicity of the lists with $B_i\le A_i$. If no negative cycle exists, shortest path distances from zero give the simultaneous componentwise largest feasible potentials. This proves sharpness of the upper endpoint $\min(1,\max M)$ over the bands. For the lower endpoint replace every load bound 1 by a common $d$. The smallest feasible $d$ is the sharp lower endpoint, found to specified tolerance by bisection. The complete event-risk interval follows by convexity of the set of laws with linear probability constraints. The running time of the simple Bellman–Ford implementation is $O(n^2\log(1/\epsilon))$ for additive endpoint tolerance $\epsilon$.

When the table comes from an equiprobable ensemble of $m$ members, scale probabilities to counts and intersect each input band with the integer lattice by rounding inward. All fixed constraints with integer $d$ now have integer lengths, and shortest paths give integer extremizers. The matching and coloring proof can assign individual jobs and use $m$ discrete colors. Splitting jobs to move toward the upper endpoint is also integral. Thus the endpoints for the original ensemble class are recovered **exactly** via integer bisection on $0,\ldots,m$. This makes no assumption that the realized underlying process follows the ensemble. A stated tie-breaking rule for rounding matters at half units.

## Exact worst-case instability of point data

Let $\delta$ be the maximum absolute difference in any entry of two *feasible* point tables. Write $a=\min(n,k+1)$. Then
$$
|\Delta D|\le(2a-1)\delta,\qquad
|\Delta\min(1,M)|\le(2n-1)\delta.
$$
Indeed, for each index $i$,
$$
A_i-B_{i-k-1}=\sum_{s=\max(0,i-k)}^i w_s-\sum_{s=\max(0,i-k)}^{i-1}v_s .
$$
The sum of absolute coefficients is at most $2a-1$, and the formula for $M$ uses $2n-1$ unit coefficients. Maxima and clipping preserve the respective constants.

Both constants are optimal. Take $w_i=c$, $v_i=c/2$ for a sufficiently small positive $c$ with $nc<1/2$. Increase every $w_i$ by $\delta$ and decrease every observed $v_i$ by $\delta$, leaving boundary conventions unchanged. For sufficiently small positive $\delta$, the characterization above proves feasibility before and after the change. The maximum load occurs on a longest available block in both tables and the upper bound stays below 1. Both inequalities become equalities. Increasing horizon alone can make the upper endpoint ill-conditioned. The lower endpoint's worst-case constant is instead controlled by the breach length for $n>k+1$.

These facts quantify the limits of an exact-query analysis. The bands may encode known rounding or specified sensitivity. Statistical coverage requires a separate simultaneous error guarantee. The band optimization alone provides no such guarantee.

