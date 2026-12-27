# Coupling quantized executions to an invertible noisy proxy

This is a distributional calculation for continuous-state neural generators. Its premise is the **classical** subtractive dither identity. It makes no claim to introducing that quantizer. We use it to upper-bound a full-generator testing divergence using a smooth proxy, including finite activation limits. The reference law is a frozen teacher, not the law of the training observations.

## Continuous dither, finite codes

For quantizer input $v$, step $\Delta>0$ and positive integer code bound $M$, let $d$ be uniform on $[-1/2,1/2)$ and independent of all past activations. Encode and reconstruct using
$$
m=\mathrm{round}(v/\Delta+d),\qquad
\widehat v=\Delta(\mathrm{clip}(m,-M,M)-d).
$$
The offset is subtracted at reconstruction, so this differs from ordinary unbiased stochastic rounding. Conditional on $v$, the **unclipped** reconstruction has the law of $v+\Delta e$ with $e$ independent uniform on $[-1/2,1/2)$. The following reverse simulation also tracks clipping. Generate $e$ from that uniform distribution, form $m=\mathrm{round}(v/\Delta+e)$ and put $d=m-v/\Delta-e$. As a function modulo one this is a reflection and translation, so $d$ is uniform. Apart from null ties, $\mathrm{round}(v/\Delta+d)=m$. Hence the realized reconstruction is exactly
$$
v+\Delta e+\Delta(\mathrm{clip}(m,-M,M)-m).
$$
Use a fresh scalar $e$ for each quantization in the computation graph. The original shifts remain jointly independent and independent of the latent variable by successive conditioning. All identities are marginal in a single generated record. Sharing one set of shifts across a batch can change the joint law of records.

Fix the resulting noise table $\xi$ and drop the final clipping term at each site. This gives a smooth proxy $W_\xi$ with additive constants at the activation sites. In the 24-step T2 network every Euler residual's Lipschitz bound is at most the product of the three spectral norms divided by 24, below one. This remains true under these shifts because $\tanh$ is 1-Lipschitz. Every step has an inverse by contraction and is $C^1$ with positive determinant. Differentiating $W_\xi$ **does not** give the derivative of the deployed piecewise translator at fixed original offsets. The two maps arise in different parameterizations of the randomness. Without this distinction the proof would be incorrect.

## Bounded overlap certificate

Let $X\sim p$, $T$ be the invertible teacher, $Q=T_\#P$, and $S$ the distribution of the clipped dithered generator in the coupling. Write $G(X,\xi)$ for the event that the smooth proxy encountered no overloaded quantization. It can be measured by checking every unclipped code on the proxy path. On $G$ both trajectories are identical. Put $z=T^{-1}(W_\xi(X))$ and
$$
\rho(X,\xi)=\frac{p(z)\,|\det DW_\xi(X)|}{p(X)\,|\det DT(z)|}.
$$
Then the ideal law obeys
$$
\boxed{\mathrm{TV}(S,Q)\le E[1-{\bf1}_G\min(1,\rho)] .}
$$
Indeed, for each fixed $\xi$ the submeasure obtained by taking the good inputs with density $p(x)\min(1,\rho)$ and pushing them through $W_\xi$ is dominated by that seed's output law in the coupling. By change of variables it is also dominated by $Q$. Average over $\xi$ to obtain a common submeasure and subtract its mass from one. The argument does not require the clipped generator to be invertible. It can be strictly better than simply adding a clipping probability to a TV bound. When reporting both laws on the same measurement grid the continuous bound remains valid by data processing, provided no other arithmetic changed.

For a fixed state-independent architecture as caps cover more of the input, steps shrink and weights tend to the teacher weights, suppose $W_\xi(X)\to T(X)$ and $DW_\xi(X)\to DT(X)$ in probability. If $P(G)\to1$, the right side tends to zero by bounded convergence in probability. This holds for the stated fixed-depth tanh architecture with bounded smooth noise tending uniformly to zero, convergence of weights and biases, growing input caps with vanishing step and unit hidden caps. This demonstrates that the continuous-noise intervention can remove the obstruction in [the fixed-seed theorem](multiplicity.md). A finite set of shifts held fixed while precision tends to infinity need not have this property. No claim follows for an arbitrary stochastic rounding rule, a stochastic teacher with no change-of-variables formula, or a discontinuous output decoder applied differently to teacher and student.

## Arithmetic and cost

If $W$ has int8 column codes $W_c$ with scales $\gamma$, the affine activation input can be computed as
$$
\Delta(m_c W_c)\odot\gamma+\big[b-\Delta(d W_c)\odot\gamma\big],
\qquad m_c=\mathrm{clip}(m,-M,M).
$$
The first term admits int32 accumulation. The bracket is an offset-specific corrected bias vector. In a bucket of records sharing shifts it can be precomputed once. For independent shifts per record this update can cost another matrix product. The formulas alone promise no increase in execution speed. A finite RNG, bias cache, or shift re-use creates a different joint law from that assumed for the ideal certificate. Continuous-noise evidence must be separated from a real finite implementation. The [T2 checks](test_model.py) exercise the algebra, an explicit finite shift lattice away from ties, clipping, Jacobians and their inverses.

