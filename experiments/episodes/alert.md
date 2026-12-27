# One threshold for all subperiods

This task fixes $0<\tau<1$ and asks for a decision for *every* contiguous forecast subperiod. The three answers are “must alert”, “must not alert”, and “ambiguous”. They compare sharp risks from the two-length interface with $\tau$, including equality on the alert side. The receiver needs no numeric entry or trajectory. All notation refers to [the quantization analysis](quantization.md).

**Claim.** One can send **one** monotone frontier of possible alerts. The frontier of necessary alerts is a deterministic function of it. Exactly $C_{n+1}$ distinct decision tables can arise for arbitrary laws, where $C_s=\binom{2s}{s}/(s+1)$. Thus $\lceil\log_2 C_{n+1}\rceil$ bits are necessary and sufficient for fixed-length coding of these ternary answers. A simpler $2n$-bit encoding admits linear construction and constant-time queries with a linear index.

**Upper bound.** The coefficients satisfy
$$
L_{ab}=\max_{a\le i\le b} U_{\max(a,i-k),i}.
$$
Each term already lies in $[0,1]$ by feasibility. Write $c_i$ for the largest $a\le i$ where $U_{ai}\ge\tau$, or $-1$ if there is none. These $c_i$ are nondecreasing and $-1\le c_i\le i$. The upper endpoint reaches $\tau$ exactly when $c_b\ge a$. The lower does so if and only if there exists $i\le b$ with $c_i\ge a$ and $c_i\ge i-k$. Any such $i$ automatically obeys $i\ge a$. Precompute
$$
h_b=\max(\{-1\}\cup\{c_i:0\le i\le b,\ c_i\ge i-k\}).
$$
A query is then two comparisons to $a$. Compute the frontier in linear time by scanning $A$ and $B$ with two monotone indices. Encode the increments of $c_i+1$ in unary with a zero after each of $n$ entries, and append ones until there are $n$ ones in total. Decoding stops after $n$ zeros. The $2n$ bits are a transmission cost, not the size of the unpacked index.

**Realizability.** Take any nondecreasing integers $-1\le c_i\le i$. In units of probability choose a sufficiently small $\epsilon>0$ such that $n\epsilon<\min(\tau,1-\tau)$. Set
$$
A_i=\tau+(c_i+1/2)\epsilon,\qquad
B_i=(i+1)\epsilon\quad (0\le i<n-1),\qquad B_{n-1}=A_{n-1},
$$
using the formula for $A_i$ through $i=n-1$. Then $B_i\le A_i$, the lists are nondecreasing and even total mass is at most 1. The characterization in [bands.md](bands.md) gives a law. Every comparison is as prescribed because $A_i-B_{a-1}\ge\tau$ exactly when $a\le c_i$. Different frontiers change at least one decision, since “must not alert” is equivalent to failing this comparison.

**Counting.** Prepend 0 to the weakly increasing sequence of $c_i+1$. The resulting $n+1$ entries obey $0\le s_j\le j$ with zero-based $j$. They count the number of down steps before the $j$th up step of a Dyck path of semilength $n+1$, completing the path with down steps. This standard bijection gives $C_{n+1}$ possibilities. Enumerative coding uses the ceiling of the base-two logarithm. The lower bound is for arbitrary laws. Particular member counts or deterministic constraints can further reduce the possibilities.

A single realized probability threshold for known trajectories also has a monotone binary frontier. Here the point is to recover both sides of *partial identification* with one frontier. No priority claim is made for monotone coding. A comparison with succinct monotone matrices and range-maximum encodings is needed.
