# T7. Shaping rounding noise for a fixed-depth graph

This follows from the local formula [T5](reuse.md). Unlike [T6](moment_law.md), the number of residual steps here need not grow. The construction has nontrivial computation and is presented as an oracle before assessing cost. The Fourier mechanism is simultaneous tiling by convolution of fundamental domains.

## Two periodizations

First absorb diagonal activation steps into coordinates, so all grids have spacing $h$ as in T5. At an input $x$ let $M(x)=I-H+B A^{-1}C$ from the smooth graph. Generate one fresh vector $U$ uniformly in $[-1/2,1/2)^m$ and add $h M(x)U$ at the activation sites before nearest rounding **without** subtracting the perturbation at reconstruction. Offsets in the sites can be dependent. Use the clean argument $x$ to compute the matrix once. Repeating the construction per residual step with fresh draws is also allowed.

Write $\chi$ for the unit box indicator. The probability of a particular tuple of codes $v$ given $x$ is exactly
$$
K_{M(x)}((v-F(x,v))/h),\qquad K_P(z)=\int\chi(z-Pu)\chi(u)\,du .
$$
For fixed $v$ the joint eligibility test for all sites has this form by topological evaluation. Each site has one value given its predecessors and the noise. This convolution with the uniform distribution on $P[-1/2,1/2)^m$ is a unit mass kernel. For any invertible $P$ it satisfies two identities,
$$
\sum_{n\in\mathbb Z^m}K_P(n-t)=1,\qquad
|\det P|\sum_{n\in\mathbb Z^m}K_P(P(n-t))=1.
$$
The first follows by periodizing the unit box, the second by unfolding the integral over $u$. Both hold for every $t$. These convolution identities for simultaneous tiling are elementary and are not claimed as new.

On a compact where $P$ and $P^{-1}$ are bounded, $K_P$ is uniformly Lipschitz jointly in its argument and $P$. Indeed a discrepancy of the indicators requires a boundary slab of one box, and the density of $Pu$ is bounded with fixed compact support. Thus a change $O(h)$ in the argument and in $P$ costs $O(h)$. In the local density proof of T5 apply this fact to the actual input root $z=x+O(h)$ with $P=M(z)$. The leading term at $T(x)$ is $q(T(x))$ times the second periodization with $P=M(x)$. It is one identically. For a compactly supported Lipschitz input density,
$$
\mathrm{TV}(S_h,Q)=O(h).
$$
All phases are allowed, including zero and resonant activations. Approximation by smooth compact densities gives convergence without the rate for arbitrary integrable input densities. With a fixed number of steps the conclusion extends by TV contraction and telescoping. For an approximate matrix field $\widetilde M(x)$ within $\epsilon$ uniformly on the relevant compact, the bound is $O(h+\epsilon)$, since the argument uses only the proximity to $M(x)$ at the particular root. The implicit constants need not be small. With only one quantized input to a velocity step, $M=I+\delta Df$ and this rule adds an ordinary uniform perturbation transformed by the step Jacobian. In one dimension this simply multiplies the usual stochastic-rounding dither width by the local absolute slope.

## Explicit version for affine output projections

Suppose a residual block is $x+C v_{\rm last}+b$, and each quantized branch site $i$ has a fixed step matrix $\Delta_i$ in its natural coordinates. Let $U_i$ be independent centered unit uniforms. Put
$$
x'=x+C\Delta_{\rm last}U_{\rm last},\qquad
v_i=Q_{\Delta_i}\big(F_i(x',w_{<i})+\Delta_i U_i\big),\qquad
w_i=v_i-\Delta_iU_i.
$$
Here $Q_\Delta$ maps to actual grid points. Return $x+C v_{\rm last}+b$ with **no** subtraction after the last matrix product. This equals $x'+C w_{\rm last}+b$. The construction uses last-site randomness before branch evaluation. In normalized coordinates its first-order perturbation of uncorrected quantizer arguments is $M U$. It implements the implicit cycle algebraically without differentiating at the clean trajectory. Earlier branch sites still require shift corrections. On a calibrated compact, the formula is an $O(h^2)$ approximation to the pre-rounding displacements of the previous rule by Taylor expansion of the smooth graph with bounded inputs and errors. The two student trajectories need not agree pathwise.

Let $D$ denote the ordinary subtractively dithered block including clipping. The last formula is **exactly** its output at the modified input $x'$ with the shared underlying offsets. The shift of the input is correlated with the offsets. Condition on all these offsets and apply data processing:
$$
\mathrm{TV}(\mathcal L(Y),\mathcal L(D(X,U)))\le
E_U\,\mathrm{TV}(\mathcal L(X+C\Delta_{\rm last}U_{\rm last}\mid U),\mathcal L(X)).
$$
For an input density with integrable weak gradient this is at most
$\tfrac12\|\nabla p\|_1 E\|C\Delta_{\rm last}U_{\rm last}\|$, linear in last-site spacing. For Euler blocks $C$ includes the time step. Uniform regularity of clean intermediate densities, comparison of each block on the clean input and Markov contraction allow this bound to be summed. Unlike the preceding infinitesimal construction this argument permits clipped grids and finite uniform offset lattices, with a matching choice for the ordinary dithered control. The translation bound concerns continuous skips. The last matrix product's offset is now used earlier, and this algebra alone does not save that product.

## Limits of this proposal

The full matrix rule may need a derivative evaluation comparable to a second network pass. A fixed per-batch table changes the joint law. A single *constant* matrix from calibration need not give a vanishing error. The deterministic predictor alone, an unbiased stochastic rounder and independent output jitter are distinct controls. Quantization of the latent, the skip or the final reporting grid can change the appropriate divergence and needs direct evaluation. Claims of a useful cost reduction, smaller RMS, better calibration or a better decision policy cannot follow just from a TV limit.
