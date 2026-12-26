"""Reproduce the prespecified task-level comparisons from aggregate counts only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SURVEYS = ["US", "GB", "IN", "AU", "CA", "PH"]
FOLDS = [f"block{i}" for i in range(1, 5)]


def processed_results():
    df = pd.read_csv(HERE / "metrics.csv")
    assert len(df) == 7 * 48 + 21 * 50
    assert (df.groupby(["dataset", "cohort", "representation"]).n.nunique() == 1).all()
    assert np.allclose(df.accuracy, df.correct / df.n)
    assert np.allclose(df.top1, (df.left + df.right) / (2 * df.n))
    for pair in ("GW", "FAQ"):
        for _, grp in df.groupby(["dataset", "cohort", "representation"]):
            res = grp.set_index("method")
            selection = res.loc[pair + "_best"]
            original = res.loc[pair + "_" + selection.choice]
            assert tuple(selection[["correct", "left", "right"]]) == tuple(original[["correct", "left", "right"]])
    return df


def table(frame, metric):
    p = frame.pivot(index="method", columns=["cohort", "representation"], values=metric)
    keys = [("all", "pearson")] + [(country, "pearson") for country in SURVEYS]
    for graph in ("presence", "cosine", "residual"):
        keys += [(block, graph) for block in (["pool128", "pool256", "pool512"] + FOLDS)]
    p = p.loc[:, keys] * 100
    p.columns = [a + "-" + b for a, b in keys]
    p["countries"] = p[[key + "-pearson" for key in SURVEYS]].mean(axis=1)
    for graph in ("presence", "cosine", "residual"):
        p["blocks-" + graph] = p[[key + "-" + graph for key in FOLDS]].mean(axis=1)
    return p


def contrasts(p):
    pairs = [("H16", "hand24"), ("J_coarse", "J_raw"),
             ("hybrid24", "hand24"), ("H16", "hybrid24"), ("H16", "H_zero"),
             ("H24", "hand24"), ("H6", "hand24"), ("H16", "hand16")]
    pairs += [("J_coarse", alternative) for alternative in
              ("J_joint", "J_mid", "J_fine", "J_equal_raw20", "J_equal_fine20", "J_equal_reverse")]
    result = []
    for left, right in pairs:
        delta = p.loc[left] - p.loc[right]
        row = dict(first=left, second=right, survey=delta["all-pearson"], films=delta["pool256-presence"])
        for label, keys in [("countries", [k + "-pearson" for k in SURVEYS]),
                            ("blocks", [k + "-presence" for k in FOLDS])]:
            changes = delta[keys]
            row[label + "_median"] = changes.median()
            row[label + "_wins"] = int((changes > 0).sum())
            row[label + "_ties"] = int((changes == 0).sum())
            row[label + "_losses"] = int((changes < 0).sum())
        row["advantage"] = all(row[key] > 0 for key in ("survey", "films", "countries_median", "blocks_median"))
        result.append(row)
    return pd.DataFrame(result)


def main():
    scores = processed_results()
    for metric in ("accuracy", "top1"):
        p = table(scores, metric)
        p.to_csv(HERE / (metric + ".tsv"), sep="\t", float_format="%.4f", na_rep="NA")
        if metric == "accuracy":
            comparisons = contrasts(p)
            comparisons.to_csv(HERE / "contrasts.tsv", sep="\t", float_format="%.4f", index=False)
            print(comparisons.iloc[:2].to_string(index=False))
            print(p[["all-pearson", "countries", "pool256-presence", "blocks-presence",
                     "pool256-residual", "blocks-residual"]].round(2).to_string())
    print("Maximum marginal residual at final GW iteration", scores.margin.max())


if __name__ == "__main__":
    main()
