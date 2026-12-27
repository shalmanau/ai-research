"""Only the first five elements of each uniform permutation enter these two maxima."""

from collections import Counter
import json
from random import Random


def simulate():
    rng = Random(54019)
    first, short = Counter(), Counter()
    for _ in range(100000):
        a, b = [0] * 50, [0] * 50
        for _ in range(10):
            order = rng.sample(range(50), 5)
            a[order[0]] += 1
            for i in order:
                b[i] += 1
        first[max(a)] += 1
        short[max(b)] += 1
    return dict(
        seed=54019,
        repetitions=100000,
        first=dict(sorted(first.items())),
        top5=dict(sorted(short.items())),
    )


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
