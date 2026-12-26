"""Independent, offline checks for spell/proof.md.

Run from the project root:
  python spell/check.py
  python spell/check.py --math-only
  python spell/check.py --checkpoint data/edits/shift821/2000.pt
The math checks use only the standard library. The network checks use CPU torch.
"""
import argparse
import hashlib
import itertools
import math
import random
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


def words(n):
    return ["".join(w) for w in itertools.product("01", repeat=n)]


class Markov:
    """Stationary, strictly positive Markov law on binary windows.

    P(1 | 0z) = (1 + value(z)) / (2**order + 1).
    P(1 | 1z) = 1 - P(1 | 0z).
    This makes the stationary block distribution uniform.
    """
    def __init__(self, order):
        self.k = order
        for b in words(order):
            assert sum(self.transition(a + b[:-1], b[-1]) for a in "01") == 1
            assert sum(self.transition(b, c) for c in "01") == 1

    def transition(self, u, b):
        p = Fraction(1 + int(u[1:] or "0", 2), 2**self.k + 1)
        return p if u[0] != b else 1 - p

    @lru_cache(maxsize=16384)
    def mass(self, s):
        p = Fraction(1, 2 ** min(len(s), self.k))
        for i in range(self.k, len(s)):
            p *= self.transition(s[i-self.k:i], s[i])
        return p

    @lru_cache(maxsize=4096)
    def rate(self, left, b, right):
        """Conditional odds from enumerated clean windows, without training."""
        return self.mass(left+b+right) / self.mass(left+right)

    def edge(self, s, i, b, radius):
        assert radius <= i <= len(s) - radius
        return self.rate(s[i-radius:i], b, s[i:i+radius])

    def path(self, left, w, right, reverse=False):
        radius = len(left)
        if reverse:
            return [self.rate(left, w[i], (w[i+1:]+right)[:radius])
                    for i in range(len(w)-1, -1, -1)]
        return [self.rate((left+w[:i])[-radius:], w[i], right)
                for i in range(len(w))]


def diamonds(law, radius, expect_flat):
    """Test insertion orders at the same gap and at distinct nearby gaps."""
    count = same = mismatch = 0
    worst = 0.0
    witness = None
    for d in range(radius + 1):
        for l, w, r, a, b in itertools.product(words(radius), words(d),
                                                 words(radius), "01", "01"):
            s = l + w + r
            i, j = radius, radius + d
            path_a = law.edge(s, i, a, radius) * law.edge(l+a+w+r, j+1, b, radius)
            path_b = law.edge(s, j, b, radius) * law.edge(l+w+b+r, i, a, radius)
            count += 1
            same += d == 0
            if path_a != path_b:
                mismatch += 1
                if witness is None:
                    witness = (l, w, r, a, b, str(path_a), str(path_b))
            if expect_flat:
                exact = law.mass(l+a+w+b+r) / law.mass(s)
                assert path_a == path_b == exact
            worst = max(worst, abs(math.log(path_a) - math.log(path_b)))
    assert (mismatch == 0) == expect_flat
    print(f"diamonds order={law.k} R={radius} checked={count} same_gap={same} "
          f"nonzero={mismatch} max_abs_curl={worst:.3g}")
    if witness:
        print("  counterexample (left, middle, right, a, b, path_a, path_b)", witness)


def all_replacements(law, radius):
    variants = [w for k in range(4) for w in words(k)]
    count, max_error = 0, 0.0
    for left, right in itertools.product(words(radius), repeat=2):
        prefix, suffix = "01"+left, right+"10"
        ratio, logsum, whole = {}, {}, {}
        # Check the class posterior of a balanced mixture of the two sources.
        masses = [law.mass(left+t+right) / 2 for t in ("", "0", "1")]
        post = [v / sum(masses) for v in masses]
        assert all(post[j] / post[0] == law.rate(left, b, right)
                   for j, b in enumerate("01", 1))
        for w in variants:
            path = law.path(left, w, right)
            ratio[w] = math.prod(path)
            logsum[w] = math.fsum(map(math.log, path))
            whole[w] = law.mass(prefix+w+suffix)
            assert ratio[w] == math.prod(law.path(left, w, right, reverse=True))
        for old, new in itertools.product(variants, repeat=2):
            assert ratio[new] / ratio[old] == whole[new] / whole[old]
            error = logsum[new] - logsum[old] - math.log(whole[new] / whole[old])
            max_error = max(max_error, abs(error))
            count += 1
        # The unconstrained optimum of the antisymmetric logistic score.
        ab, ba = whole["01"], whole["10"]
        score = math.log(ab / ba)
        assert abs(float(ab/(ab+ba)) - 1/(1+math.exp(-score))) < 1e-14
    assert max_error < 1e-12
    print(f"all replacements order={law.k} R={radius} checked={count} "
          f"exact_ratios=True max_abs_log_error={max_error:.3g}")


def separated_edits(law, radius, seed, trials=512):
    """Check multiple disjoint replacements, varying lengths and order."""
    rng = random.Random(seed)
    bits = lambda n: "".join(rng.choices("01", k=n))
    max_error = 0
    for t in range(trials):
        left = bits(radius + rng.randrange(5))
        gaps = [bits(radius + rng.randrange(4)) for _ in range(2 + t % 4)]
        changes = []
        for _ in gaps:
            a = bits(rng.randrange(4))
            b = bits(rng.randrange(4))
            if a == b:
                b = "1" if a == "0" else "0"
            changes.append((a, b))
        old = left + "".join(a+s for (a, b), s in zip(changes, gaps))
        new = left + "".join(b+s for (a, b), s in zip(changes, gaps))
        pos = len(left)
        rates = []
        for (a, b), gap in zip(changes, gaps):
            l = old[pos-radius:pos]
            r = old[pos+len(a):pos+len(a)+radius]
            rates.append(law.mass(l+b+r) / law.mass(l+a+r))
            pos += len(a) + len(gap)
        exact = law.mass(new)/law.mass(old)
        assert math.prod(rates) == exact
        max_error = max(max_error, abs(math.fsum(map(math.log, rates)) - math.log(exact)))
    assert max_error < 1e-12
    print(f"separated edits order={law.k} R={radius} checked={trials} "
          f"exact_ratios=True max_abs_log_error={max_error:.3g}")


def math_checks():
    for k, radius in [(1, 1), (2, 2), (2, 3), (3, 3)]:
        law = Markov(k)
        diamonds(law, radius, expect_flat=True)
        all_replacements(law, radius)
        separated_edits(law, radius, seed=841 + 10*k + radius)
    # With insufficient radius, a true population-optimal local score can curl.
    diamonds(Markov(2), 1, expect_flat=False)
    # With sufficient radius but only the left character encoded.
    law = Markov(1)

    def left_only(l, x):
        return sum(law.mass(l+x+r) for r in "01") / sum(law.mass(l+r) for r in "01")

    a_first = left_only("0", "1") * left_only("1", "0")
    b_first = left_only("0", "0") * left_only("0", "1")
    assert a_first != b_first
    print(f"compressed features order=1 R=1 left=0 a=1 b=0 "
          f"path_a={a_first} path_b={b_first} nonzero_curl=True")


def check_network(net, label, torch):
    """Compare fused computations to standalone, non-overlapping input windows."""
    r, v, d = net.R, net.V, net.D
    n, batch = 11, 3
    x = torch.randint(1, v, (batch, 2*r+n))
    net.eval()
    eps = 1e-10 if net.E.weight.dtype == torch.float64 else 2e-4
    stats = {}

    def compare(key, x, y):
        assert x.shape == y.shape and x.numel()
        err = (x-y).abs().max().item()
        assert math.isfinite(err) and err <= eps, (key, err)
        stats[key] = max(stats.get(key, 0), err)

    # Reference implementation deliberately does not call features(), windows()
    # or pair(). Each half is computed from its own standalone R-character input.
    def window(fragment):
        assert fragment.size(1) == r
        z = net.backbone(net.E(fragment))
        assert z.shape == (batch, 1, d)
        return z[:, 0]

    with torch.inference_mode():
        blank, skip, order = net(x)
        cached = net.features(x)
        ins, sub, swap = net.odds(x)
        for g in [0, 1, 2]:
            for i in range(n+1-g):
                left = window(x[:, i:i+r])
                right = window(x[:, i+r+g:i+2*r+g])
                single = net.read(torch.cat([left[:, :d//2], right[:, d//2:]], -1))
                compare(f"features{g}", cached[g][:, i], single)
                if g < 2:
                    logits = net.head(single)
                    compare(f"logits{g}", (blank, skip)[g][:, i], logits)
                    ref = logits[:, :1] if g == 0 else logits.gather(1, x[:, r+i:r+i+1])
                    compare(f"odds{g}", (ins, sub)[g][:, i], logits-ref)
                else:
                    a, b = x[:, r+i], x[:, r+i+1]
                    s = ((net.order(a*v+b)-net.order(b*v+a))*single).sum(-1)
                    compare("order", order[:, i], s)
                    compare("swap", swap[:, i], -s)
                    y = x.clone()
                    y[:, r+i:r+i+2] = y[:, r+i:r+i+2].flip(1)
                    compare("reverse", net(y)[2][:, i], -order[:, i])
                    y[:, r+i:r+i+2] = torch.randint(1, v, (batch, 2))
                    compare("hidden_pair", net.features(y)[2][:, i], cached[2][:, i])

        # All alternative nonblank values at each target, keeping other tokens fixed.
        pos, candidate = torch.meshgrid(torch.arange(n), torch.arange(1, v), indexing="ij")
        pos, candidate = pos.flatten(), candidate.flatten()
        take = x[0, r+pos] != candidate
        pos, candidate = pos[take], candidate[take]
        assert len(pos) == n*(v-2)
        for start in range(0, len(pos), 64):
            i = pos[start:start+64]
            rows = torch.arange(len(i))
            y = x[0].expand(len(i), -1).clone()
            before = net(y)[1][rows, i]
            y[rows, r+i] = candidate[start:start+64]
            after = net(y)[1][rows, i]
            compare("hidden_logits", after, before)
            assert torch.equal(before, after), "Leak or batch-dependent arithmetic."

        # Actual insertion at any gap reproduces the unedited gap's logits.
        for i in range(n+1):
            glyph = torch.randint(1, v, (batch, 1))
            edited = torch.cat([x[:, :r+i], glyph, x[:, r+i:]], dim=1)
            compare("gap_to_skip", blank[:, i], net(edited)[1][:, i])
            inv = net.odds(edited)[1][:, i, 0]
            direct = ins[:, i].gather(1, glyph).squeeze(1)
            compare("inverse", direct, -inv)
    print(f"network={label} D={d} R={r} V={v} dtype={net.E.weight.dtype} "
          f"standalone_pairs={3*n*batch} hidden_mutations={len(pos)} "
          + " ".join(f"{key}={value:.3g}" for key, value in stats.items()))


def check_learned_curl(model, torch):
    """Illustrative curl on a single fixed artificial context, not a quality metric."""
    assert model.V == 28 and model.R <= 32
    radius = model.R
    l = "the final sentence printed on the page had a missing "
    r = " in the middle of a very short and simple sentence"

    def encode(s):
        return [ord(c)-96 if c != " " else 27 for c in s]

    left, right = encode(l[-radius:]), encode(r[:radius])
    letters = range(1, 27)
    # First row supplies all first-insertion logits. Subsequent rows are
    # shifted contexts after inserting a on the left or b on the right.
    context = [left+right]
    context += [left[1:]+[a]+right for a in letters]
    context += [left+[b]+right[:-1] for b in letters]
    x = torch.tensor([row+[27,27] for row in context])
    with torch.inference_mode():
        z = model.odds(x)[0][:, 0, 1:27]
    path_a = z[0, :, None] + z[1:27]
    path_b = z[0, None, :] + z[27:].T
    curl = (path_a-path_b).abs()
    assert torch.isfinite(curl).all()
    print("Illustration only, fixed artificial context and 676 ordered letter pairs: "
          f"learned_abs_curl_mean={curl.mean().item():.6g} "
          f"learned_abs_curl_max={curl.max().item():.6g}")


def network_checks(checkpoint):
    import torch
    from joins import JoinNet

    torch.set_num_threads(1)
    torch.manual_seed(321913)
    print("torch", torch.__version__, "CPU threads=1 seed=321913")
    for radius in (1, 2, 4, 8, 16, 32):
        model = JoinNet(D=32, R=radius)
        check_network(model.double(), "random", torch)
    if checkpoint:
        print("checkpoint", checkpoint, "sha256", hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model = JoinNet(**ck["cfg"])
        model.load_state_dict(ck["state"])
        check_network(model, "trained", torch)
        check_network(model.double(), "trained", torch)
        if model.V == 28 and model.R <= 32:
            check_learned_curl(model, torch)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that verification remains enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    math_checks()
    if not args.math_only:
        network_checks(args.checkpoint)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
