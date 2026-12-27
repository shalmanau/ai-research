# Hidden quantization does not require independent coins at every site

This is a sufficient moment condition for the T6 **hidden network**, conditional on the rounded state code. The state interpolation itself still needs smooth code probabilities. Compressing the support of an arbitrary state kernel can destroy those derivatives.

## The exact conditional requirement

For $m$ hidden scalar sites write $e=(e_1,\ldots,e_m)$ for their actual additive errors in graph order, including all dependencies. Suppose the support is contained in $[-Ch,Ch]^m$ and all joint moments $\mathbb E[e^\gamma\mid q]$ of total degree at most $R-1$ agree with a common distribution independent of the state code $q$, with zero first moments. Then the T6 upper proof goes through without any conditional independence among hidden sites. Indeed the graph expansion at a fixed state code needs just these finitely many moments. The previous backward replacement argument also works by replacing the **whole vector** at once and applying multivariate Taylor expansion. The graph must permit smooth evaluation with externally supplied errors as before.

If the graph consists of parallel layers of scalar sites, joint $(R-1)$-wise independent uniforms within each layer, freshly generated after the preceding layers, suffice. Conditional on the preceding layers each activation is then fixed. Every monomial of total degree at most $R-1$ touches at most $R-1$ distinct sites in a layer. Its conditional expectation factors into the required scalar moments. Proceed backwards through layers. This argument fails for an arbitrary serial chain driven by a single reused set of uniforms since the later preactivations themselves reveal earlier draws.

A concrete real-valued construction for a width-$m$ layer takes $R-1$ independent uniform numbers $U_0,\ldots,U_{R-2}$ and gives site $j$ the fractional part of $\sum_{l=0}^{R-2} j^l U_l$. For any at most $R-1$ distinct sites, the corresponding integer matrix has full row rank by the Vandermonde determinant. Every nonzero integer frequency of their joint law maps to a nonzero integer frequency of the original uniforms, so their distribution is product Haar. For the three-code quantizer this uses two independent continuous uniforms per layer. Exact real uniforms are not finite random bits.

## A sharp worst-case atom count

Let
$$
D=\binom{m+R-1}{R-1}.
$$
For each fixed state code, one can retain at most $D$ admissible hidden histories while preserving all joint moments through order $R-1$. Indeed the vector of all corresponding monomials has $D$ entries, one constant. Its expectation lies in the convex hull of the finitely many original hidden histories. Carathéodory's theorem in the affine hyperplane of the constant coordinate gives at most $D$ histories. Weights may depend on the state code and all model parameters. Since the state codes are countable, no measurable-selection hypothesis is needed here.

An explicit finite-graph procedure avoids enumerating $R^m$ histories. Traverse the original fresh conditional quantizers in graph order. At site $j$ expand the active prefixes by all possible next codes. Preserve moments of all errors up to this site by eliminating affine dependencies in the monomial vectors until at most $\binom{j+R-1}{R-1}$ prefixes remain. Extending an already compressed prefix distribution preserves the correct moments before the next elimination because each new conditional scalar moment through order $R-1$ is constant over the prefixes. Induction proves the claim. This is a support-size argument. Solving the successive linear systems may cost more than the original network.

The count $D$ is necessary for generic simultaneous hidden inputs if one requires **all** these moments exactly. Take $m$ parallel unit-grid values $t\in(0,1)^m$. The output is $n\in\mathbb Z^m$. If the centered errors $n-t$ have the prescribed constant joint moments, then each raw moment $\mathbb E[n^\gamma]$ is the polynomial $t^\gamma$ plus terms of strictly smaller total degree. These $D$ polynomials are linearly independent. For any fixed list of fewer than $D$ integer vectors the linear span of their monomial vectors is a proper subspace of $\mathbb R^D$. Membership of the polynomial target in that span forces at least one nonzero polynomial in $t$ to vanish. Its zero set is null. The countable union over all such lists is still null, including lists without a bound on code distance. Thus fewer than $D$ histories cannot realize the target for almost every input vector. This is a worst-case support theorem for the moment constraints, not a necessity theorem for arbitrary schemes satisfying a final TV inequality.

For $R=3$ this gives $D=(m+1)(m+2)/2$, equal to 2,145 for a width-64 layer. On a $D$-point support one uniform real can realize the mixture. The index entropy is at most $\log_2 D$. Arbitrary real weights cannot in general be implemented exactly by a fixed number of unbiased binary digits.

## What finite mixture weights cost

Round the probabilities of the at-most-$D$ retained hidden histories to multiples of $1/M$ using largest remainders with a fixed tie rule. The signed difference from the exact weights has total mass zero and sum of magnitudes at most $D/M$ at every state code. Let $g_q=p\pi_q$ for a clean time-step input. Subtract the common translation by $\eta f(q)$ from all terms before bounding this difference. Since each velocity differs from $f(q)$ by $O(h)$, translation continuity in $W^{1,1}$ and (3) of partial-randomization.md give
$$
\begin{aligned}
\Big\|\sum_{q,j}(w_{qj}-\widehat w_{qj})g_q(\cdot-\eta V_{qj})\Big\|_1
&\le C (D/M)\eta h\sum_q\|\nabla g_q\|_1\\
&\le C (D/M)\eta .
\end{aligned}
$$
Therefore the final added TV cost is at most $C L D/M$, in addition to the base law. This bound is uniform in the number of time steps at fixed horizon. It requires the state quantization law to remain the ideal T6 law in this comparison. With $M=2^b$, one fixed-length random index suffices for the hidden network at each step. For constant graph size and order three, taking $M$ of order $D/(h^2+\delta^2)$ retains the ideal global rate.

For a three-code hidden layer, a different implementation draws pairwise independent uniform $b$-bit words, then uses the midpoint inverse CDF at each site. Such words can be generated by independent $b$-bit blocks indexed by $\lceil\log_2(m+1)\rceil$ bits: assign each site a distinct nonzero binary mask and take the bitwise exclusive-or of the selected blocks. Any two distinct masks are linearly independent over the two-element field. The resulting two words are independent and uniform. Rounding the two cumulative probabilities at each scalar site changes each first or second moment of its error by at most $C h^j/M$ for degree $j=1,2$. Pairwise independence gives the same order for mixed moments. With fresh blocks per layer, replacing layers backwards and expanding to degree two as in partial-randomization.md costs per layer
$$
C\left[\eta/M+(\eta h+\eta^2)/M+\eta h^2+\eta^3\right].
$$
The global additional cost on top of the three-code rate is $O(L/M)$ with constants depending on the fixed graph. This construction needs neither computing a support reduction at run time nor the exponentially large full product table. It changes the joint law of a layer. The guarantee is the TV comparison of final outputs, not equality of the internal trajectories.
