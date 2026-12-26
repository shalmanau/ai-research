"""Verify the cyclic leave-one-out fan-in criterion without model dependencies.

Run with Python 3.10+ as python ring/check_capacity.py.
A mask lists backward offsets including zero. Output i predicts token i+1.
"""

from functools import lru_cache
from itertools import product
from math import prod


def feasible(n, widths):
    """Does a cyclic schedule of these widths exist?"""
    return (n >= 2 and bool(widths) and min(widths) >= 1
            and 1 + sum(m - 1 for m in widths) <= n - 1 <= prod(widths))


def construct(n, widths):
    """Construct exact masks. Each partial sumset is an ordinary interval."""
    if not feasible(n, widths):
        raise ValueError("Infeasible cyclic leave-one-out widths")
    w, upper = n - 1, prod(widths)
    masks = []
    for m in reversed(widths):
        upper //= m
        # Largest feasible interval size before the last width m.
        u = min(upper, w - m + 1)
        if m == 1:
            shifts = (0,)
        else:
            shifts = tuple(j * (w - u) // (m - 1) for j in range(m))
        masks.append(shifts)
        w = u
    assert w == 1
    return tuple(reversed(masks))


def balanced(total, depth):
    q, r = divmod(total, depth)
    return (q,) * (depth - r) + (q + 1,) * r


def minimum_widths(n, depth):
    """Minimize the total number of allowed offsets, including self edges."""
    if n < 2 or depth < 1:
        raise ValueError("Need n >= 2 and depth >= 1")
    lo, hi = depth, n - 2 + depth
    while lo < hi:
        total = (lo + hi) // 2
        if prod(balanced(total, depth)) < n - 1:
            lo = total + 1
        else:
            hi = total
    widths = balanced(lo, depth)
    assert feasible(n, widths)
    return widths


def fewest_paths(n, depth):
    """Among minimum-edge schedules, minimize the number of offset paths.

    This secondary optimization only concerns the path count. It need not
    maximize predictive accuracy. It is optional for building sparse masks.
    """
    total = sum(minimum_widths(n, depth))

    @lru_cache(None)
    def search(budget, layers, minimum, need):
        if minimum * layers > budget or prod(balanced(budget, layers)) < need:
            return None
        if layers == 1:
            return (budget,)
        best = None
        for m in range(minimum, budget // layers + 1):
            rest = search(budget - m, layers - 1, m, (need + m - 1) // m)
            if rest is not None:
                candidate = (m,) + rest
                if best is None or prod(candidate) < prod(best):
                    best = candidate
        return best

    widths = search(total, depth, 1, n - 1)
    assert widths is not None and feasible(n, widths)
    return widths


def path_counts(n, masks):
    """Count structural paths to every offset by modular convolution."""
    counts = [1] + [0] * (n - 1)
    for shifts in masks:
        updated = [0] * n
        for j, count in enumerate(counts):
            for shift in shifts:
                updated[(j + shift) % n] += count
        counts = updated
    return counts


def check_construction(n, widths):
    masks = construct(n, widths)
    for m, shifts in zip(widths, masks, strict=True):
        assert len(set(shifts)) == len(shifts) == m
        assert min(shifts) == 0 and max(shifts) < n
    counts = path_counts(n, masks)
    assert counts[-1] == 0 and min(counts[:-1]) >= 1
    assert sum(counts) == prod(widths)
    return masks


def exhaustive(n, depth):
    """Visit every ordered tuple of masks containing zero, without pruning.

    The lookup table is built by naive pairwise modular addition. Its states
    are bitsets of offsets, so this check does not assume interval structure.
    """
    options = range(1, 1 << n, 2)
    offsets = {a: tuple(i for i in range(n) if a & (1 << i)) for a in options}
    sizes = {a: len(offsets[a]) for a in options}
    table = {}
    for a in options:
        for b in options:
            support = 0
            for i in offsets[a]:
                for j in offsets[b]:
                    support |= 1 << ((i + j) % n)
            table[a, b] = support

    goal = (1 << (n - 1)) - 1
    possible = set()
    total = valid = 0
    for masks in product(options, repeat=depth):
        total += 1
        reached = 1
        for mask in masks:
            reached = table[reached, mask]
        if reached == goal:
            valid += 1
            possible.add(tuple(sizes[a] for a in masks))
    assert total == 2 ** ((n - 1) * depth)
    all_widths = product(range(1, n + 1), repeat=depth)
    predicted = {w for w in all_widths if feasible(n, w)}
    assert possible == predicted, (n, depth, possible ^ predicted)
    for widths in possible:
        check_construction(n, widths)
    edges = min(sum(w) for w in possible)
    paths = min(prod(w) for w in possible if sum(w) == edges)
    assert sum(minimum_widths(n, depth)) == edges
    optimum = fewest_paths(n, depth)
    assert sum(optimum) == edges and prod(optimum) == paths
    return total, valid, len(possible)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that verification remains enabled.")
    total = valid = profiles = 0
    for n in range(2, 9):
        for depth in range(1, 5 if n <= 6 else 4):
            nt, nv, np = exhaustive(n, depth)
            total += nt
            valid += nv
            profiles += np
            print(f"N={n} L={depth} schedules={nt} exact={nv} profiles={np}")
    print(f"Exhaustive: {total} schedules, {valid} exact, {profiles} feasible profiles")
    checked = 0
    for n in range(2, 259):
        for depth in range(1, 15):
            check_construction(n, minimum_widths(n, depth))
            checked += 1
    print(f"Constructive checks for minimum-edge masks: {checked}")
    for n, depth in [(64, 3), (65, 3), (66, 4), (128, 7), (257, 4), (1024, 10)]:
        widths = fewest_paths(n, depth)
        masks = check_construction(n, widths)
        print(f"N={n} L={depth} widths={widths} edges={n*sum(widths)} "
              f"paths={prod(widths)} masks={masks}")


if __name__ == "__main__":
    main()
