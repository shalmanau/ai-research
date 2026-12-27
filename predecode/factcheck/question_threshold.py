"""Set a strict per-question score cutoff for questions with no valid candidate.

Input JSONL: {"id":"q1","scores":[-1.0,0.2],"labels":[0,0]}. Higher is better.
Every calibration question must have no correct answer in its candidate list.
An optional test file may include both kinds. Test IDs must be disjoint.
Use independent complete questions, the same fixed model and retrieval policy.
There is no network access and no text or identifiers are printed.
"""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path


def load(path):
    examples = {}
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            if not isinstance(data, dict) or set(data) != {"id", "scores", "labels"}:
                raise ValueError(f"line {i} must contain id, scores and labels")
            key = data["id"]
            if type(key) not in (str, int) or not str(key).strip() or str(key).strip() in examples:
                raise ValueError(f"line {i} requires a distinct ID")
            scores, labels = data["scores"], data["labels"]
            if (
                not isinstance(scores, list)
                or not scores
                or not isinstance(labels, list)
                or len(labels) != len(scores)
            ):
                raise ValueError(f"line {i} requires equal nonempty lists of scores and labels")
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in scores):
                raise ValueError(f"line {i} requires finite scores")
            if any(type(x) != int or x not in (0, 1) for x in labels):
                raise ValueError(f"line {i} requires integer 0 or 1 labels")
            examples[str(key).strip()] = tuple(zip(scores, labels, strict=True))
    if not examples:
        raise ValueError("the input contains no questions")
    return examples


def cutoff(scores, target):
    if not 0 < target < 1 or not scores:
        raise ValueError("supply scores and a target strictly between zero and one")
    k = (len(scores) + 1) * target.numerator // target.denominator
    return (sorted(scores, reverse=True)[k - 1] if k else None), k


def best(candidates):
    return max(candidates, key=lambda row: row[0])


def evaluate(rows, threshold):
    absent = invalid = right = wrong = 0
    for candidates in rows:
        possible = any(y for _, y in candidates)
        absent += int(not possible)
        score, correct = best(candidates)
        if threshold is None or score <= threshold:
            continue
        if not possible:
            invalid += 1
        elif correct:
            right += 1
        else:
            wrong += 1
    return dict(
        no_answer=absent,
        issued_without_answer=invalid,
        false_issue_rate=invalid / absent if absent else None,
        answerable=len(rows) - absent,
        correct_issued=right,
        incorrect_choice=wrong,
        answerable_abstentions=len(rows) - absent - right - wrong,
    )


def report(calibration, test, target):
    if any(y for group in calibration.values() for _, y in group):
        raise ValueError("use only questions with no correct candidate for calibration")
    if test and set(test) & set(calibration):
        raise ValueError("calibration and test contain common IDs")
    scores = [best(candidates)[0] for candidates in calibration.values()]
    t, k = cutoff(scores, target)
    out = dict(
        questions=len(scores),
        requested_rate=float(target),
        rank=k,
        threshold=t,
        rule="abstain" if t is None else "issue only when maximum score is strictly above threshold",
        marginal_bound_if_exchangeable=k / (len(scores) + 1),
    )
    if test:
        out["test"] = evaluate(list(test.values()), t)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("calibration", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument(
        "--target", type=Fraction, default=Fraction(1, 50), help="fraction 0 to 1, default 0.02"
    )
    args = p.parse_args()
    try:
        result = report(load(args.calibration), load(args.test) if args.test else None, args.target)
    except (OSError, ValueError, OverflowError) as err:
        p.error(str(err))
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
