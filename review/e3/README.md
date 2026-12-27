# Independent E3 audit

**Verdict.** The proposed list is sufficient and necessary. I found no counterexample. Every listed coordinate is necessary even for the **lower endpoint alone**. For the upper endpoint alone, the exact minimal list has a small exception. When $H=2k+1$ and $k\ge3$, discard both central adjacent pairs. In every other case the original list is minimal for the upper endpoint too. The universal separation constant $1/3$ cannot be increased.

The only source was the [blind question](question.md), SHA256 `10332f45227b16951c2fb9b0b2c9ae527bc3e70c18001c19e8584d7ab42bf698`. I used an independent proof and direct linear programs over all binary strings. No lead code, proof or empirical output was consulted. This document concerns mathematical validity only.

## 1. Cutting every long run into a supply and a demand

Write $d=H-k$. A binary string is a sequence of maximal alternating constant runs. Its run graph has vertices $(b,t)$ for a new run of bit $b$ starting at $t$, and a terminal at $H$. A run $[i,j]$ is an arc $(b,i)\to(1-b,j+1)$, with the two terminal states identified. A source at time 0 supplies the starting bits. For a law on strings the full arc loads are

$$
r^b_{i,j}=q^b_{i,j}-q^b_{i-1,j}-q^b_{i,j+1}+q^b_{i-1,j+1},
$$

where an interval protruding from the string has probability zero. This is inclusion-exclusion for maximality. Conversely, every decomposition of the same feasible unit flow into source-to-terminal paths gives the same moments. Each interval moment sums the loads of the covering runs of that bit.

Mark a 1-run of length at least $k$. The masses of marks starting at $i$ and of marks ending immediately before $t$ are

$$
\alpha_i=q^1_{i,i+k-1}-q^1_{i-1,i+k-1},\quad 0\le i\le d,
\qquad
\beta_t=q^1_{t-k,t-1}-q^1_{t-k,t},\quad k\le t\le H.
$$

Put $M=\sum_i\alpha_i=\sum_t\beta_t$. It is the expected number of marks. Remove every marked arc, retaining a demand at its tail and a supply at its head. All remaining arcs are unmarked and carry their original loads. The initial source and final terminal remain. In the cut graph, every complete path of the original graph breaks into unmarked segments. A path with $m\ge1$ marks gives $m-1$ segments from a mark exit to a subsequent mark entry, and exactly one segment from its last mark exit to the terminal. A path with no mark gives neither kind. Zero-length terminal segments count when the final mark ends at $H$.

Let $F$ be maximum flow from the mark-exit supplies to the mark-entry demands, using unmarked loads as capacities. Let $G$ be maximum flow from the mark-exit supplies to the terminal with the same capacities, excluding the mark-entry demand arcs. Then

$$
\boxed{\inf P(E)=M-F,\qquad \sup P(E)=G.}
$$

To see sharpness, subtract an optimizing subflow of the desired type, with its endpoint supplies and demands, from the original unmarked loads. The residual is nonnegative, balanced at each internal vertex with its remaining supplies and demands, and acyclic. Decompose it into source-to-demand segments. Restore every removed marked arc at its original load, pairing the arriving and departing segment masses at its endpoints by splitting as needed. This is possible even if multiple marked arcs share an endpoint. Time increases strictly across runs, so segments cannot close into cycles. The resulting law retains every original run load and every selected optimizing segment. Additional segments of the optimized type would contradict maximality. The two endpoints may use different decompositions.

If $H\le2k$, a string cannot have two separated marks, hence $P(E)=M$. In particular $H=k$, $H=k+1$ and $H=2k$ need no special interior queries.

## 2. A smaller graph that only needs the listed observations

Assume $H>2k$. A path leaving a mark begins a zero run no earlier than $k$. A subsequent mark must start no later than $d$. Keep only

$$
U_t=(0,t),\quad k\le t\le d-1,
\qquad V_t=(1,t),\quad k+1\le t\le d.
$$

Use a source arc of capacity $\beta_t$ into each $U_t$. A mark exit at time $t\ge d$ has no possible subsequent mark, and goes directly to the escape terminal with capacity $\beta_t$. Include the following unmarked arcs.

- $U_t\to V_s$ for $t<s\le d$, capacity $r^0_{t,s-1}$.
- $V_t\to U_s$ for $t<s\le d-1$ and $s-t<k$, capacity $r^1_{t,s-1}$.

Each $V_t$ has a link terminal arc of capacity $\alpha_t$. The total original load at $(b,t)$ is $C^b_t=q^b_{t,t}-q^b_{t-1,t}$. Add an escape terminal arc for the remainder of this load after subtracting the retained outgoing unmarked capacities and any link terminal capacity. These remaining arcs exit beyond all possible later marks. There is no way back to an active vertex. Optimizing to the link terminal alone gives $F$, and optimizing to the escape terminal alone gives $G$. Collapsing the escape arcs is lossless. Any chosen fractions can be distributed among the original exiting arcs and continued to the end within the original loads, since the discarded future has no mark reachable from those arcs. For example, split proportionally to outgoing loads at each subsequent vertex in temporal order. Incoming selected mass never exceeds that vertex's original load.

The zero-run differences inspect intervals from $t-1$ through $s$, all inside $[k-1,d]$. The one-run differences inspect intervals inside $[k,d-1]$ of length at most $k+1$. The vertex loads use adjacent pairs in $[k-1,d]$. Singletons are free. For a pair, $q^0_{i,i+1}=1-p_i-p_{i+1}+q^1_{i,i+1}$. These are exactly the available inputs. Thus for **every** full feasible completion of the partial observations, both endpoints have the same formula. Since a completion exists by hypothesis, the range over the partial observations coincides with the full range. Convex mixing fills the entire interval.

## 3. Necessity constructions

Extend every displayed string by fixed zeros as needed to match the desired positions and $H$. For a target interval $[a,b]$ write $L=b-a+1$. Except where stated otherwise, compare the equally weighted laws on $(x,y)\in\{00,11\}$ and on $(x,y)\in\{01,10\}$. A displayed power means a repeated bit, including deterministic run blocks depending on $x$ or $y$. Singletons and all moments depending on one variable alone match. The check for each construction is that a longer constant interval meeting both variable sides is impossible. Repetitions and complemented adjacent bits used below are themselves forced by full pair and singleton observations. For example equal marginal bits with $P(11)=P(1)$ must agree, and $P(00)=P(11)=0$ forces opposite bits.

**Marked lengths $k$ or $k+1$, $L\ge3$.** Place $x1^{L-2}y$ at $[a,b]$. Only $q^1_{a,b}$ changes. For $L=k$ the event is $xy=1$. For $L=k+1$ it is $x\lor y$. Both laws have identified probabilities differing by $1/2$.

**Marked pairs when $k=2$.** Place $xy$ at the target, with immediate left neighbor $1-x$ and immediate right neighbor $1-y$ whenever present. Every other bit is zero. No longer constant interval containing the pair exists. Every other adjacent 11 probability is zero. Hence the event is just the chosen pair, with both endpoint differences $1/2$. This includes $H=2$ and both edge positions.

**Central zero intervals of length $L\ge3$.** Use
$$1^{k-1}\,x0^{L-2}y\,1^{k-1}.$$
There is room on each side because $k-1\le a$ and $b\le H-k$. Only $q^0_{a,b}$ changes. The event equals $x\lor y$, giving an identified difference $1/2$.

**Short central one intervals of length $3\le L<k$.** Use
$$(1-x)^k\,x1^{L-2}y\,(1-y)^k.$$
The exterior blocks fit because $a\ge k$ and $b\le H-k-1$. They are complementary to the adjacent endpoints, so no constant interval crossing both endpoints extends farther. The only possible marks come from the exterior blocks. Thus $P(E)=1-q^1_{a,b}$, with difference $1/2$. The same exterior construction works for a central **pair** when $k\ge3$ and there are at least $k$ bits on *both* sides. In this case either pair representation is equivalent and the gap is $1/2$.

**Any remaining central pair, $k\ge3$.** One side has $k-1$ places and the other has at least $k$, since $H>2k$. Reflect the string if necessary to put the longer side on the right. In the following four-bit words interpret $uxyv$ as $u^{k-1}xyv^k$, with the target pair $xy$. Give each listed word mass $1/3$ within its law.

| Law I | Law II |
|---|---|
| 0100 | 0110 |
| 1010 | 1001 |
| 1101 | 1100 |

Both laws have the same $(u,x)$ and $(y,v)$ pair distributions, and every constant triple in the four-bit representation has zero mass. They differ only in the central pair after the pair equivalence. The event is $(u\land x)\lor v$. In Law I it has mass $1/3$, a minimum because $P(v=1)=1/3$. In Law II the full observations force the law. The event $y=1$ implies $x=1$ by the central pair, $v=0$ by the right pair, and $u=0$ by the absence of 111. This consumes the entire $u=0$ marginal. The $x=0$ mass must then have $u=1,y=0,v=1$ by the absence of 000 on $xyv$. The remaining atom is 1100. The lower endpoint is therefore $2/3$. The gap is exactly $1/3$.

This proves necessity of every listed query for the lower endpoint, including central adjacent pairs, while preserving all *other* full observations. Hence no fixed family of other interval coordinates can replace a missing one.

## 4. Directional refinement for the upper endpoint

Every identified-probability witness above changes the upper endpoint too. For a boundary pair with $H\ge2k+2$ and $k\ge3$, use the same three words per law but now interpret $uxyv$ as

$$u^{k-1}xyv(1-v)^k.$$

This needs exactly one additional place on the longer side. The added block is forced by adjacent complementarity and repeated equality, so it creates no new differing moment. Since $yv=11$ is impossible, the event is $(u\land x)\lor (1-v)$. Law I attains probability 1, and Law II is forced as before with probability $2/3$. This proves upper-endpoint necessity in this case.

For $H=2k+1$ put $p=P(X_k=0)$, $c=q^0_{k-1,k+1}$, $A=\alpha_{k+1}$, $B=\beta_k$. The active graph consists only of $U_k,V_{k+1}$ and their link. Its capacity is $r=P(X_{k-1}X_kX_{k+1}=101)$. Write $C=C^0_k$ and $D=C^1_{k+1}$. Direct escape from $U_k$ has capacity $C-r$, and escape from $V_{k+1}$ has capacity $D-A$. The forced number of links in the maximal-escape solution is therefore

$$
\max(0,B-C+r-\min(r,D-A))=\max(0,A+B-C-D+r),
$$

using $B\le C$. Since $C+D-r=p-c$, the upper endpoint is

$$
\boxed{\sup P(E)=M-\max(0,A+B-p+c).}
$$

For $k\ge3$ this needs neither central pair. For $k=2$ the pairs are already marked-length observations and remain necessary. The lower endpoint here is $M-\min(A,B,r)$, which does depend on both pairs when $k\ge3$. This identifies the exact upper-only list for all cases.

## 5. Sharpness of the uniform 1/3 separation

Consider the left boundary pair $x=X_{k-1},y=X_k$ with $k\ge3$, $H>2k$. Reflect for the other boundary. Let two full feasible inputs agree elsewhere and differ by $\delta>0$ in $P(xy=11)$. In the reduced graph, both $C^0_k$ and the single arc capacity for $U_k\to V_{k+1}$ decrease by $\delta$ when the pair increases. All other retained arc capacities, including the escape remainder, are unchanged. Changing a single capacity can alter either max flow by at most $\delta$. It also changes either flow by at most $B=\beta_k$, the only supply entering $U_k$.

The larger-pair law has at least $\delta$ mass each on 11 and 00 by fixed singletons. Any mark ending just before $k$ requires $xy=10$, so $B\le1-2\delta$. Consequently the absolute change of either sharp endpoint is bounded by

$$
\min(\delta,B)\le\min(\delta,1-2\delta)\le1/3.
$$

The three-atom examples attain this limit for the lower endpoint, and also for the upper endpoint where that boundary pair is necessary. A uniform separation larger than $1/3$ is impossible.

## 6. Direct optimization and falsification attempts

The [LP checker](check.py) enumerates all $2^H$ binary strings, computes interval features and target indicators directly, and solves separate minimization and maximization problems over the probability of each string. Constant observations are used only to eliminate impossible strings. It also implements the reduced graph using an independent augmenting-path routine. The [directional checker](directional.py) verifies the stronger claims. The [small search](search_witness.py) found the four-bit three-atom template by exhaustive enumeration of small laws.

Run from the root of this local research repository with NumPy and SciPy installed.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python review/e3/search_witness.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python review/e3/check.py 10
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python review/e3/directional.py
```

All $2\le H\le10$ and all $2\le k\le H$ were tested. The 315 full/reduced/graph comparisons covered seven feasibility profiles for every $(H,k)$, including deterministic inputs, sparse laws, dense random laws and conditioning on the target event. Maximum absolute discrepancy was $5.28\times10^{-15}$ or less. All 384 coordinate witnesses preserved every other full moment as exact integer counts and produced the required LP endpoint gap, with minimum $0.33333333333333276$ in floating point. The upper-only exception was checked on 70 additional laws at $(H,k)=(7,3),(9,4)$, with maximum discrepancy $1.26\times10^{-14}$ or less. These are numerical checks. The universal conclusion relies on the proof.

- [All joint comparisons](joint_results.csv)
- [Lower and joint witnesses](witness_results.csv)
- [Directional tests](directional_results.csv)
- [Upper-only exception](exception_results.csv)
