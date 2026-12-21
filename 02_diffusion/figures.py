"""Recompute descriptive summaries and three figures from the recorded trials."""
from experiment import ROOT, V, SEEDS, WINDOWS, N_MASK, torch, data, select
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DARK, TEAL, RED, BLUE = "#23395B", "#007D79", "#C64F36", "#366CAF"
plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "axes.spines.right": False,
    "axes.spines.top": False, "axes.edgecolor": "#B3BFCA", "axes.labelcolor": DARK,
    "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK, "axes.titleweight": "bold",
    "axes.titlecolor": DARK, "axes.titlepad": 11, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 120
})


def summaries():
    df = pd.read_csv(ROOT / "results.csv")
    p = pd.read_csv(ROOT / "context.csv")
    assert len(df) == 38*len(SEEDS)
    assert p.groupby("seed").size().eq(33).all()
    assert df[["seed","variant","case","method","calls"]].duplicated().sum() == 0
    _, gold = data()
    # Recover the exact number of masked spaces in each seed.
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(9000 + seed)
        hidden = select(torch.rand(gold.shape, generator=rng),
                        torch.ones_like(gold, dtype=torch.bool), N_MASK)
        n = int(hidden.sum())
        ns = int((hidden & (gold == 0)).sum())
        rows = df[df.seed == seed]
        df.loc[df.seed == seed, "acc_space"] = (
            (n*rows.acc).round() - ((n-ns)*rows.acc_nonspace).round()) / ns
    keys = ["variant","case","method","calls"]
    metrics = ["acc","acc_nonspace","acc_space","exact","auc","precision_k","fixed","harmed","delta"]
    aggregated = df.groupby(keys)[metrics].agg(["mean","std"])
    aggregated.columns = [a+"_"+b for a,b in aggregated.columns]
    aggregated.to_csv(ROOT / "summary.csv")
    # Average shuffles within a model before comparing independent training runs.
    perm = p.groupby(["seed","fraction"], as_index=False).mean(numeric_only=True).drop(columns="rep")
    perm.to_csv(ROOT / "context_by_seed.csv", index=False)

    def vals(variant, case, method, calls, name="acc"):
        return df.loc[(df.variant==variant)&(df.case==case)&(df.method==method)&(df.calls==calls)
                     ].set_index("seed")[name].sort_index()

    def ctrl(fraction, metric):
        return perm.loc[perm.fraction==fraction].set_index("seed")[metric].sort_index()

    comparisons = {}
    for metric in ("acc","acc_nonspace","acc_space"):
        ref = vals("mask","restore","conf",8,metric)
        comparisons["conf8_minus_random8_"+metric] = ref - vals("mask","restore","random",8,metric)
        comparisons["conf8_minus_conf1_"+metric] = ref - vals("mask","restore","conf",1,metric)
    own = vals("joint","self","critic",8)
    comparisons["critic_minus_frozen_acc"] = own - vals("joint","self","unchanged",6)
    comparisons["critic_minus_conf8_acc"] = own - vals("joint","restore","conf",8)
    comparisons["joint_minus_mask_conf8_acc"] = vals("joint","restore","conf",8) - vals("mask","restore","conf",8)
    for metric in ("auc","delta"):
        ref = vals("joint","self","critic",8,metric)
        comparisons["synthetic_minus_self_"+metric] = vals("joint","synthetic","critic",8,metric) - ref
        comparisons["permuted_minus_self_"+metric] = ctrl(1,metric) - ref
    differences = pd.DataFrame(comparisons)
    assert differences.notna().all().all()
    differences.to_csv(ROOT / "paired.csv")
    return df, perm, differences


def panel(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#E6EAED", lw=.85)


def draw(df, perm):
    fig, axes = plt.subplots(1,2, figsize=(10,4.35), layout="constrained")
    fig.suptitle("Один проход и поэтапное восстановление текста", fontsize=15, weight="bold")
    for ax, metric, title in zip(axes, ["acc", "acc_nonspace"],
                                ["Все скрытые символы", "Без пробелов в эталоне"]):
        panel(ax, title, "Вызовы модели", "Точность, %")
        z = df[(df.variant=="mask") & (df.case=="restore")]
        for policy, name, color in [("conf","По уверенности",TEAL),("random","Случайный порядок",RED)]:
            v = z[(z.method == policy) | (z.calls == 1)].groupby("calls")[metric].agg(["mean","std"])*100
            x = np.arange(len(v))
            ax.plot(x, v["mean"], color=color, lw=2, marker="o", label=name)
            ax.fill_between(x,v["mean"]-v["std"],v["mean"]+v["std"],color=color,alpha=.12)
            ax.set_xticks(x, v.index)
    axes[0].legend(loc="lower left", fontsize=9)
    fig.savefig(ROOT / "decoding.png", dpi=180)
    plt.close(fig)

    sub = df[(df.variant=="joint") & (df.method=="critic")]
    fig, axes = plt.subplots(1,2, figsize=(10,4.2), layout="constrained")
    fig.suptitle("Одинаковые места ошибок, разные результаты проверки", fontsize=14, weight="bold")
    for ax, metric, title, unit, coeff in [
            (axes[0], "auc", "Распознавание ошибок", "AUROC", 1),
            (axes[1], "delta", "Польза от пересмотра", "Изменение точности, п. п.", 100)]:
        panel(ax,title,"",unit)
        pair = pd.DataFrame({
            "Собственные":sub[sub.case=="self"].set_index("seed")[metric],
            "Перестановка":perm[perm.fraction==1].set_index("seed")[metric],
            "Подмены":sub[sub.case=="synthetic"].set_index("seed")[metric]
        })*coeff
        for _, row in pair.iterrows():
            ax.plot(range(3), row.values, color="#AAB8C6", alpha=.8, lw=1, marker="o", markersize=4)
        ax.plot(range(3), pair.mean(), color=TEAL, lw=2.3, marker="o", markersize=7)
        for i,v in enumerate(pair.mean()):
            ax.annotate(f"{v:.3f}" if coeff==1 else f"{v:+.2f}", (i,v), (0,20),
                        ha="center", textcoords="offset points", weight="bold", color=TEAL)
        ax.set_xticks(range(3), pair.columns)
        ax.set_xlim(-.35,2.35)
        ax.set_ylim((.5,1.005) if coeff==1 else (-.55,2.1))
        if coeff==100:
            ax.axhline(0,color=RED,lw=1,ls="--")
    fig.savefig(ROOT / "revision.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1,2, figsize=(10,4.2), layout="constrained")
    fig.suptitle("Перестановки с неизменной матрицей путаницы", fontsize=14, weight="bold")
    for ax, metric, label, coeff, color in [(axes[0],"auc","AUROC",1,BLUE),
            (axes[1],"delta","Изменение точности, п. п.",100,TEAL)]:
        panel(ax, "Распознавание ошибок" if coeff==1 else "Баланс правок",
              "Доля ошибок, взятых для перестановки, %",label)
        for _, z in perm.groupby("seed"):
            ax.plot(z.fraction*100,z[metric]*coeff,color="#AAB8C6",lw=1,alpha=.9,marker="o",ms=3)
        v = perm.groupby("fraction")[metric].mean()*coeff
        ax.plot(v.index*100,v,color=color,marker="o",lw=2.3)
        ax.set_xticks(v.index*100)
        if coeff == 100:
            ax.axhline(0,color=RED,lw=1,ls="--")
    fig.savefig(ROOT / "permutation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw(*summaries()[:2])
