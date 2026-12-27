# T5a. Detecting shared rounding offsets without seeing them

## Question

A table of shifts shared across records allows the second matrix product of the finite subtractive quantizer to be cached. Records still have exactly the right one-sample marginal for that quantizer. We ask whether an auditor with only the final reported records and the quantized network can detect the dependence in a **batch of 64** records. The detector never sees the shifts, ranks, input noise, actual internal states or teacher outputs. The white-box assumption is material.

[Theory](reuse.md) predicts nonvanishing joint error at shrinking mesh, not a practical signal at eight bits. Dither across candidates was already used in [Song, 2026](https://arxiv.org/abs/2611.11780) for planning, with errors of selection assessed when reusing the draw across optimization iterations. The comparison here holds the exact one-row law fixed and considers independent random inputs to a final sample generator. Classical dither, random effects, lattice equidistribution, the spectral test for lattice tilings and the use of Fourier probes are prior tools. See also Vladimirov [1501.04237](https://arxiv.org/abs/1501.04237) for torus and inverse-image methods on discretized linear systems. A conditional row law can vary with a hidden variable even if it is harmless for every one-row task. Practical downstream harms require separate tests.

## Fixed design

Use the three H8a development checkpoints, the T3 finite arithmetic and exact 16-bit offsets at each activation. T3 one-row results are known. No cross-record dependence result has yet been obtained on these samplers. For a shared group, draw one full offset table and reuse it across 64 iid Gaussian latents. For fresh groups draw a table independently for every latent. Use actual uniform odd offsets at deployment, not ranks, since sharing **ranks** has a different law. Preserve the 24 separate steps, per-channel offsets, binary32 state, clipping and deterministic order. Primary outputs are the T3 fixed20 records and binary16 is a mandatory sensitivity. Treat both signs of zero numerically as zero. Check all group and single-row computations for unintended cross-record channels.

Calibrate on 4,096 independent fresh records. Then evaluate 256 independent groups of 64 in each arm. Independent Gaussian and offset streams from NumPy default_rng with seeds [77101, source index (Power=0, Kin=1, White=2), arm, role], arms 0 calibration, 1 fresh, 2 shared, roles 0 Gaussian and 1 offsets, in blocks of 256 rows. No offset table or sample shared across arms. Only an independent one-record null law and known matrices/steps are available for calibrating features, with separate centering for each release format. Do not select settings by performance.

## Fixed detector

Invert the real W8 weight-only proxy at the reported output and recover the real incoming states $x_t$ by backward iteration. Let $P_t$ be the column-vector step Jacobian. Let $L_{t,j}$ be the derivative of the step output with respect to the additive perturbation at site $j=0,1,2$ for the incoming state and two tanh outputs. Thus $L_{t,0}=P_t-I$. Use real T2 steps $\delta_{t,j}$ for the three quantizers. Put $D_t=P_t^{-1}$. In reverse order, starting with $V_{24}=0$, compute
$$
B_t=V_{t+1}+\sum_{j=1,2}\delta_{t,j}^2 L_{t,j}L_{t,j}^\top,\qquad
V_t=D_t(B_t+\delta_{t,0}^2 L_{t,0}L_{t,0}^\top)D_t^\top .
$$
Here $V_t$ is the sensitivity Gram matrix for the continuous proxy's recovered state to unit perturbations in normalized activation sites. The corresponding matrix for the state **including the current additive perturbation**, in units of its step, is
$$
U_t=D_t(I+B_t/\delta_{t,0}^2)D_t^\top .
$$
Indeed $I-D_t L_{t,0}=D_t$. Thus $(D_t)_{ii}$ is the coefficient of the quantizer's own error and $(U_t)_{ii}$ is the squared norm of the complete row of the inverse matrix in the phase theorem. We approximate its other sinc factors by the quadratic Taylor approximation to log-sinc. This approximation affects power only. Use complex features
$$
v_{ti}(y)=\operatorname{sinc}(D_{t,ii})\exp\left[-\frac{\pi^2}6\max(0,U_{t,ii}-D_{t,ii}^2)\right]\exp(2\pi i x_{t,i}/\delta_{t,0}).
$$
Subtract the calibration feature mean. The group score is the mean real inner product over all ordered pairs of distinct records in the group. Evaluate the same estimator on (1) unweighted inverse state phases, (2) diagonal coefficient without damping, (3) centered output in whitened units, (4) centered inverse latent and (5) centered output Gaussian kernels with bandwidths $0.25\sqrt d,\sqrt d,4\sqrt d$. The last three use the exact finite calibration mean embedding. Also report simple group prefixes of 16 and 32 as sensitivities. The comparison among the three inverse phase features isolates the value of the approximation. No broad claim about the best possible discriminator follows.

## Statistical decision

Rank shared groups high. Primary statistic is the area under the ROC curve (AUC), using half credit for ties and holding the calibration bank fixed. Use 4,000 stratified bootstrap replicates over whole groups, independent resampling per arm and paired resampling across controls, fixed seed 77002 plus source index. Report a one-sided lower percentile at .05/3 for the primary AUC per source, with a distribution-free bounded-differences sensitivity. Uncertainty here refers to simulated groups for fixed networks. A task passes if the primary score at fixed20 and 64 has point AUC at least .85, the lower percentile exceeds .75, and the point estimate exceeds the strongest raw-output or clean-latent control (3–5) by .10. Require two of three tasks. This gate concerns the inverse phase approach. Claim additional practical utility of dynamic damping only if it beats both other phase features by .03 on at least two. Report all sensitivity results even on failure. No retroactive substitution of another score for the primary. Do not equate distinguishability of batches with downstream utility loss or prediction risk.
