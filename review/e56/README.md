# Independent E5/E6 derivation

I used only the [blind problem](question.md), SHA256 `765d08ee880865de29052865d7d1e6c1d340e8de18157beb5bdef7761f4e763e`, and my earlier run-probability audit. No PI proof, code or empirical output was consulted. This initial argument was recorded before running the new comparison tests.

## 1. Exact trigger representation

For a string x put y_i=1 when positions i,…,i+k−1 are all ones. The feasible length-n binary vectors y are exactly those with **at least k zeros between distinct one-runs**. A zero of x separating maximal long runs blocks at least k windows between them. Conversely replace each one-run [l,r] of y by [l,r+k−1] of x and fill all other positions with zero. These replacements leave at least one zero between the corresponding one-runs of x. The observations are P(y_i=1)=w_i and P(y_i=y_{i+1}=1)=v_i.

Set v_{−1}=v_{n−1}=0. Define the cumulative starts and ends of y-runs

$$
S_i=\sum_{j=0}^i(w_j-v_{j-1}),\qquad E_i=\sum_{j=0}^i(w_j-v_j).
$$

Both sequences are zero at negative indices. Then w_i=S_i−E_{i−1}, v_i=S_i−E_i, and S_{n−1}=E_{n−1}. In particular the cumulative coordinates are determined by the observations. For any total mass M, with observations on that same mass scale, the exact feasibility conditions are

1. S and E are nondecreasing from zero.
2. E_i ≤ S_i at every i, with equality at the final index.
3. S_i − E_{i−k−1} ≤ M at every i.

For necessity, a y-run [l,r] occupies a resource over [l,r+k]. No two occupied intervals on one string can intersect. The total load at i is exactly S_i−E_{i−k−1}. For sufficiency, use the mass line [0,S_{n−1}). Assign every point a start index by the first S_i exceeding that point and an end index by the first E_i exceeding it. Condition 2 ensures every end is at or after its start. At i the active run points form [E_{i−1},S_i), and occupied points form [E_{i−k−1},S_i). Reduce the mass line modulo M. No two occupied points collide by condition 3. Thus each residue defines a valid y and hence x. With integer coordinates and M, all masses can be decomposed into unit slots. The case M=0 uses the zero measure.

## 2. Sharp subhorizon endpoints

A subhorizon of x is described by the inclusive indices [a,b] of its y windows. On the probability scale M=1 the sharp endpoints are

$$
L_{ab}=\max_{a\le i\le b}\left(S_i-E_{\max(a-1,i-k-1)}\right),
\qquad U_{ab}=\min(1,S_b-E_{a-1}).
$$

This costs O(n) preprocessing, O(1) per upper bound and O(b−a+1) per lower bound. Equivalently L is the largest union probability over contiguous sublists of at most k+1 windows inside [a,b]. Those short lists cannot include two distinct y-runs in one string, so each short-list union is identified. If b−a ≤ k both endpoints equal S_b−E_{a−1}. In particular this covers H=k and H≤2k.

The upper bound follows by counting intersecting y-runs, whose total mass is S_b−E_{a−1}. The residue construction attains the upper bound simultaneously for every [a,b], since the run points meeting the interval form [E_{a−1},S_b) before reduction.

For the lower bound, restrict the cumulative counts to [a,b]. Initialize all starts before a to zero, use w_a starts at a, then use starts w_i−v_{i−1} for i>a. Use ends w_i−v_i through b−1 and w_b ends at b. Local occupancy at i is exactly S_i−E_{max(a−1,i−k−1)}. A law supported on strings with at least one local hit must carry at least that much mass for each i. Conversely apply the residue construction locally with mass M=L_{ab}, and add a zero string of mass 1−L_{ab}. This achieves the local lower bound. The same argument applies to scaled integers with M an integer slot count.

**Extension with exterior observations.** If the sublist is short, the local value is already forced in any global law. Otherwise b−a ≥ k. On ≤k consecutive bits there is at most one one-run, but its start and end marginals need not specify its joint law. A proposed shortcut by gluing on k-bit values would therefore need a separate proof. Instead use the following interval coloring argument, which does not require that uniqueness.

Fix any global law's weighted y-runs with their original start and end pairings. Their occupied intervals are [l,r+k]. Color only the runs that intersect [a,b] before expansion. At an index i in [a,b] their occupied load is the expression in L_{ab}. At earlier times every occupied selected interval still covers a, and at later times every occupied selected interval also covers b. Thus the maximum load is L_{ab}. Assign distinct colors to overlapping intervals in increasing order of left endpoints, using a palette of total size L_{ab}. Each newly processed interval sees already colored conflicting intervals all containing its left endpoint, so there is enough unused color mass. Weighted intervals can split their mass into measurable color pieces. Integer weights need only unit colors.

An exterior-left run has end r<a and occupied right endpoint at most a+k−1. Every selected interval ends in occupied space at or after a+k, and each exterior-right interval starts after b. Since b−a≥k, the two exterior families cannot overlap. Extend the coloring to the left in decreasing order of occupied right endpoints, now using the full unit palette. All already colored neighbors of each such interval contain its right endpoint, so the global load constraint suffices. Extend to the right in increasing order of starts. Every color now defines a string, with all original starts and ends retained. Only the L_{ab} palette can hit [a,b]. This proves that exterior observations cannot change either endpoint. A different coloring may be needed for each lower endpoint.

## 3. Empirical laws and bands

Multiply each w,v band by m. Round its lower endpoint up and upper down with exact arithmetic, intersect with [0,m], and reject inverted bands. Impose these bounds on S_i−E_{i−1} and S_i−E_i, along with conditions 1–3 for M=m. There are O(n) variables and constraints, all difference bounds. Encode X−Y≤d as arc Y→X of integer weight d. A negative cycle is a certificate of impossibility. Otherwise shortest-path potentials from an added source with zero-weight outgoing arcs give integral values after subtracting the potential of the zero coordinate. The residue construction supplies m strings, including possible repetitions.

For the upper full-horizon endpoint, maximize S_{n−1} by taking its distance from the zero node in the original feasible graph. These distances are finite because each S_i is upper bounded through E_{i−1}, and E_i≤S_i. Shortest distances satisfy every constraint and attain that upper bound. Clip to m, then divide by m. For the lower endpoint, binary search an integer M in [0,m], tightening all occupancy bounds to M while retaining the original band scaling by m. The smallest feasible M, divided by m, is sharp by the construction with M active slots plus m−M all-zero slots. Bellman–Ford gives O(n² log(m+1)) time and O(n) working memory before expanding witnesses. Exact band endpoints and integer arithmetic avoid boundary failures.

## 4. Simultaneous quantization

Work in units of one released string, multiplying all coordinates by R. Observations and sharp endpoints use differences of the 2n numbers consisting of zero, S_0,…,S_{n−1}, E_0,…,E_{n−2}, followed by maxima or clipping at R. Feasibility uses difference constraints with integer right sides. Sort their residues modulo one and cut the circle in a largest gap. Round by a common shifted floor, keeping zero fixed. More explicitly take t to be the first residue following the chosen gap, and use f(x)=floor(x−t)−floor(−t). Every integer difference bound is preserved because f is nondecreasing and f(x+d)=f(x)+d for integer d. All rounding errors lie in an interval of width at most 1−1/(2n). Thus every difference has error at most that width, and maxima and clipping preserve the bound. The resulting integer arrays yield R strings. A horizon-independent bound of 1/R **does hold**.

The exact worst-case error when w,v and both endpoints matter is

$$
\boxed{(1-1/(2n))/R.}
$$

For sharpness let d=1/(2n) and choose w_i=1+d, v_i=1−d on the scaled domain. Then S_i=1+(2i+1)d, E_i=(2i+2)d for i<n−1 and E_{n−1}=S_{n−1}=2−d. The occupancy is at most 2−d<R for R≥2. Any integer release with error strictly below 1−d must assign every w and every observed v the integer one, forcing full upper one instead of 2−d. This includes n=1, where even rounding w alone needs error 1/2.

## 5. Endpoints only

When v accuracy is dropped, w remains observed as singleton-window endpoints. The exact minimax error, again divided by R after working on the scaled domain, is

$$
\boxed{
\frac1R\begin{cases}
1/2 & n=1,\\
2/3 & n=2,\\
1-1/(2n-2) & n\ge3 .
\end{cases}}
$$

For n≥3 omit S_0 and E_{n−2} from the shifted-floor construction. The remaining 2n−2 coordinates include zero and have pairwise difference errors at most d=1−1/(2n−2). The only endpoint expressions depending on either omitted coordinate are w_0 and w_{n−1}, including when inside a maximum. Complete S'_0 by rounding S_0 to the nearest integer and clamping to [E'_0,S'_1]. Its error is at most d because the two bounds separately move by at most d. Complete w'_{n−1} by rounding w_{n−1} and clamping to [S'_{n−1}−S'_{n−2}, S'_{n−1}−E'_{n−3}]. Both bounds move by at most d. Put E'_{n−2}=S'_{n−1}−w'_{n−1}. This restores all monotonicity and nonnegativity conditions. The occupancy at zero is safe since S'_0≤S'_1≤R for k≥1. No occupancy uses E_{n−2}. All endpoint errors are therefore bounded by d.

For the matching lower bound let h=1/(2n−2), S_0=1, S_i=1+(2i−1)h for i≥1, E_i=(2i+2)h for i≤n−3, E_{n−2}=1, E_{n−1}=S_{n−1}. This is feasible because the last S equals 2−h. Every consecutive two-window union is 1+h and every interior singleton window w_i, 1≤i≤n−2, equals 1−h. Error strictly less than 1−h would force all these released endpoints to equal one. Their telescoping alternating sum is S'_{n−1}, hence the released full upper equals one, giving error 1−h. The argument includes k=1 because two windows still cannot include separate y-runs.

For n=2 put x=w_0,y=w_1,z=S_1. Feasibility is 0≤x,y≤z≤R and z≤x+y. The three endpoints determine exactly these three numbers. Set d=2/3, and for each value a write l_a=ceil(a−d), u_a=floor(a+d). Then l_z≤u_x+u_y because the integer difference is strictly below z+1−d−(x+y−2(1−d))≤1. Choose z'=l_z, x'=min(u_x,z'), y'=min(u_y,z'). The intervals are nonempty, l_x,l_y≤l_z, and x'+y'≥z'. Conversely x=y=1/3,z=2/3 cannot be released with error strictly smaller than 2/3. For n=1 use nearest rounding with the midpoint witness.

## 6. Independent checks and alternative argument

[The check script](check.py) compared direct LPs over all 2^H source strings against both global and local formulas at H=1,…,8. There were 108 laws, 990 subhorizons, 3,744 one-direction optimization problems and maximum absolute gap 2.34×10⁻¹⁵. In 3,220 integer-band cases direct enumeration found 1,709 feasible and 1,511 infeasible. All results agreed with the shortest-path method and all 3,418 constructed extremizing witnesses met the original bands. The quantization witnesses were checked against 47,140 candidate releases across 128 configurations. All 1,664 shifted-round constructions passed exact rational support, error and witness checks. See [counts](checks.json). Reproduce with `python check.py` from this directory, NumPy and SciPy installed.

After the independent proof, PI confirmed agreement and pointed to Doerr on TU rounding. A separate [difference-graph argument](cycle_bound.md) explains the n=2 exception by counting measured arcs per simple cycle, distinguishing integer constraints that are absent from the objective. This also covers arbitrary subsets of adjacent intersections as a sufficient rounding guarantee. 

The [cycle proof](cycle_bound.md) now also derives the exact minimax factor for any designated subset of the adjacent intersections. A single omitted interior intersection can have a k-dependent answer at R=2. This extension was developed after the requested blind derivation and tested independently by exhaustive finite search.
