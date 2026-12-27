# Finite member counts for all three-way decisions

Fix $H,k,n$ and an alert threshold $0<\tau<1$. Imagine that a consumer requires released probabilities in the original two-list format, representable as counts of $R$ equal-weight paths. Can a smaller ensemble reproduce **every** tri-state decision for all contiguous forecast periods? No numerical-accuracy objective is imposed for this feasibility question.

Let $T=\lceil R\tau\rceil$ and let $c_i$ be the [possible-alert frontier](alert.md). Preserving $c$ is both necessary and sufficient. The following test takes $O(n)$ time including the construction of a witness table.

## Criterion for an individual frontier

Let
$$
J=\{s\ge0:\ c_i=s\text{ for some }i>s\},\qquad
P_j=\#\{s\in J:\ s\le j\}.
$$
In particular $P_j=0$ at negative indices and $P_{n-1}=P_{n-2}$. The criterion consists of three families of inequalities
$$
\begin{aligned}
P_i-P_{c_i} &\le T-1 &&(c_i<i),\\
P_i-P_{i-k-1} &\le R &&(\text{all }i),\\
P_{c_i-1}-P_{i-k-1}&\le R-T &&(c_i\ge0).
\end{aligned}
$$

**Necessity.** In any feasible realization with integer potentials, whenever $0\le c_i<i$ the comparisons
$$
A_i\ge T+B_{c_i-1},\qquad A_i\le T-1+B_{c_i}
$$
force an increment at least one at $B_{c_i}$. Thus $B_j-B_s\ge P_j-P_s$ for any $j\ge s$. Also $B_i\le A_i$, and the load condition is $A_i-B_{i-k-1}\le R$. Combining these inequalities gives the criterion. For $c_i=-1$, use just the upper comparison $A_i\le T-1$. When $c_i-1<i-k-1$ the third requirement follows from $R\ge T$.

**Sufficiency.** Set $B_i=P_i$ for $i<n-1$. Use $A_i=P_i$ if $c_i=-1$, and otherwise
$$
A_i=\max(P_i,T+P_{c_i-1}).
$$
Finally set $B_{n-1}=A_{n-1}$. These lists are nondecreasing. All loads are feasible by the last two conditions. The lower comparison is automatic. When $0\le c_i<i$ the increment at $c_i$ is exactly one, so both arguments in the maximum are at most $T-1+B_{c_i}$. The same upper comparison at $c_i=-1$ follows from the first condition. The terminal substitution does not affect a comparison or load. The [feasibility theorem](bands.md) supplies a distribution of $R$ equal-weight strings realizing these potentials. The table need not be a subset of the input trajectories.

## Exact worst-case resolution

For a target grid to preserve every possible frontier of an arbitrary input law, the following are necessary and sufficient.
$$
\boxed{T\ge\lfloor n/2\rfloor+1,\qquad
 R-T\ge\max(0,\min(k-1,n-2)).}
$$

**Upper bounds on constraints.** If $c_i<i$, every member of $J$ in $(c_i,i]$ must be witnessed at a different later index. Their number is bounded by both $i-c_i\le i+1$ and $n-1-i$, hence by $\lfloor n/2\rfloor$. For $c_i\ge0$ count the members of $J$ in $(i-k-1,c_i-1]$. If $c_i<i$ this has at most $k-1$ nonnegative places and at most $n-2$. If $c_i=i$, the only additional candidate $i-1$ cannot occur as a delayed frontier because the sequence is nondecreasing and has already reached $i$. Thus the second displayed bound suffices for the third constraint. Also $P_i-P_{i-k-1}\le\min(k+1,n-1)$, covered by the two displayed requirements since $T\ge2$ when $n\ge2$. For $n=1$, all constraints are trivial.

**Witnesses.** Let $p=\lfloor n/2\rfloor$. For $p>0$, set the first $p$ entries to $-1$, the next $p$ to $0,\ldots,p-1$ in order, and any final entry to $p-1$. The first inequality of the criterion at $i=p-1$ forces $T\ge p+1$. For the other requirement take $c_i=i-1$ throughout, so $J=\{0,\ldots,n-2\}$ when $n\ge2$. The third inequality at the final index forces $R-T\ge\min(k-1,n-2)$. These frontiers are realizable by unrestricted input laws by [the constructive proof](alert.md).

For $H=20,k=4,\tau=1/5$, all frontiers are possible at $R=51$. Universal preservation requires $R\ge41$. The individual criterion can permit much smaller grids. If the threshold on the released grid can be remapped, the optimal universal member count is the sum of the two lower bounds. No claim follows for several thresholds on the same release or for accuracy of individual probabilities. One can add the two comparisons defining $c_i$ to the difference constraints when minimizing the maximum numerical loss. The separate [minimax error guarantee](quantization.md) no longer applies under these extra constraints.

