# When a rejected token survives in the cache

**Research note and artifact description · 27 December 2026**

## Abstract

Causal language model inference often reuses the keys and values of the last accepted token after discarding a speculative suffix. Does the retained state depend on a rejected token? We test three public ONNX decoders with dynamic activation quantization on CPUs. With input shape, mask, prefix cache and visible output fixed, two rejected proposals lead to different greedy continuations within four steps in 20 of 89 eligible SmolLM2‑135M prefixes on EPYC. On Xeon the counts are 26/90 for SmolLM2 and 18/84 for Qwen2.5‑0.5B. Replacing the sole retained new cache entry with its one-token counterpart removes the effect in the paired test.

The same dependence has a probabilistic consequence. Let Kᵢⱼ be the first-slot probability of j when the second input is i. Summing shifted likelihoods over all two-token continuations gives tr K. Sixteen diagonal entries already sum to at least 1.024990571852 on one SmolLM2 context at temperature 1, using full denominators. With draft probabilities q and desired law p, standard acceptance irrevocably commits mᵢ = min(qᵢ, Kᵢᵢ). Over all unrestricted residual distributions, the exact minimum total variation from p is the sum of positive (mᵢ − pᵢ). For an untruncated SmolLM2‑135M draft and SmolLM2‑360M verifier, two words certify a minimum error of 0.140741680819 on one example. Eight inspected proposals certify more than 0.01 on 47/192 held-out inputs, narrowly missing the preregistered frequency criterion of 48.

Per-position quantization and attention and output projections matched to single-token execution eliminate all observed discrepancies in a live, two-model greedy decoder on 96 task prompts, versus 36 changed continuations with the stock verifier. Total model time is higher than ordinary sequential generation. Rescoring finished sequences with the repaired eight-position graph is 1.78× faster than one-token scoring in a separate experiment.

Independently, replacing all seven peer requests while retaining the same batch size, slot and sequence lengths changes 119/128 SmolLM2 and 54/64 Qwen continuations. A per-request graph matches isolated runs in both peer assignments. A held-out factorial experiment on 64 further SmolLM2 prompts separates peer interference from the change in floating-point arithmetic induced by the matrix shape. Separating output projections alone changes peer sensitivity from 62/64 to 62/64. Separating activation scales alone brings it to 0/64, though 960 of 1,024 logit blocks still differ from an isolated call. All observations are specific to the measured exports and runtime paths.

In a further 64 unseen contexts with 32 generated positions, the isolated, stock batched, per-request scales only, and fully matched variants required 101.98, 27.99, 29.66 and 62.31 seconds of model time including prefill. The scales-only graph preserved all greedy outputs and KV entries relative to isolation, but 1,984 of 2,048 logit blocks differed. Its 3.44× throughput relative to isolated calls measures eight concurrent requests on one CPU thread. The fully matched version reproduced every checked logit and cache block.

## Scope and related work

- [When Fixed Width Is Not Enough, v4](https://doi.org/10.5281/zenodo.25110345), pp. 16 and 18, already proposes a rejected-tail check and gives a constructed counterexample. Our contribution here is a measured persistent effect in public decoders with a causal rescue and end-to-end controls.
- [A Masked Future Is Not a Hidden Future](https://arxiv.org/abs/2611.36044) establishes a mechanism through shared MXFP8 quantization in attention. [LLM.int8()](https://arxiv.org/abs/2208.07339) and other work develop fine-grained scaling. [Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) discusses batch invariance. These ideas predate the present work.
- [Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html) establish exactness under a common target. [Fu](https://doi.org/10.5281/zenodo.23309889) studies candidate-dependent draft proxies with a fixed target. We keep the draft law fixed and change the evaluated target row.
- This note makes no priority claim. No experiment was run on proprietary GPT inference systems. No user-data extraction or general accuracy increase is established.

## Entry points

[Walkthrough](START.md) · [Measured traces and contrasts](../intsafe/README.md) · [Offline probability certificate](prove.py) · [Full recalculation](recheck.py) · [Theory of the acceptance constraint](../intsafe/forced.md) · [Independent batch verification](../indexbridge/review_batch.md) · [Russian report](research.pdf)
