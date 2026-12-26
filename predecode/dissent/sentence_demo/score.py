"""Use the separate reference file to score a finished assignment."""
from pathlib import Path
import argparse
import numpy as np


def score(tag, result):
    with np.load(Path(__file__).with_name('answers.npz'), allow_pickle=False) as key:
        expected = key[tag]
    n = len(expected)
    reverse = np.argsort(expected)
    predicted = result['order']
    if not np.array_equal(np.sort(predicted), np.arange(n)):
        raise ValueError('Expected one match per item')
    hits = int((predicted == expected).sum())
    direct = int((result['left'] == expected).sum() + (result['right'] == reverse).sum())
    print(tag, hits, 'of', n, f'({hits/n:.2%})')
    print('Before assignment, both directions:', direct, 'of', 2 * n)
    return hits, direct


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with np.load(args.output, allow_pickle=False) as outcome:
        score(args.tag, outcome)
