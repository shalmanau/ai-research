"""Recompute three screening metrics from the repository's archived per-item data.

This is a retrospective exercise. No model is run and no new replication can be
claimed from the same observations. See history.json for the decision criteria.
"""

import csv
import json
import os
import sys
from collections import Counter
from math import fsum
from pathlib import Path
from statistics import mean

RESULTS = Path("predecode/results")


def rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paired(filename, group, variants, keys, strata):
    """Refuse duplicate observations and unequal or incomplete cohorts."""
    arms = {variant: {} for variant in variants}
    for row in rows(filename):
        if row[group] not in arms:
            continue
        arm = arms[row[group]]
        key = tuple(row[k] for k in keys)
        if key in arm:
            raise ValueError(f"{filename}: duplicate {key}")
        arm[key] = row
    cohort = next(iter(arms.values())).keys()
    if (
        any(arm.keys() != cohort for arm in arms.values())
        or Counter(key[0] for key in cohort) != strata
    ):
        raise ValueError(f"{filename}: inconsistent cohort")
    return arms


def loop():
    name = "bp-ouro-documents.csv"
    arms = paired(
        name,
        "method",
        ["round", "bosfull", "full", "lead", "raw"],
        ["task", "index"],
        {"imdb": 48, "bills": 48, "xsum": 48},
    )
    scores = {
        label: mean(float(r["accuracy"]) for r in arm.values())
        for label, arm in arms.items()
    }
    return dict(
        candidate=scores["round"],
        baseline=scores["bosfull"],
        cost=3,
        baseline_cost=4,
        n=len(arms["round"]),
        evidence=(
            f"{name}, по 91 позиции на документ. Три цикла с вектором против четырёх с BOS. "
            f"Дополнительные контроли в процентах: без вектора {scores['raw']:.3f}, "
            f"с доработкой первого слова {scores['lead']:.3f}, "
            f"четыре цикла без BOS {scores['full']:.3f}. "
            "Стоимость в циклах при равной длине, без разовой подготовки вектора. "
            "Прогноз следующего токена не измеряет рассуждение или задержку."
        ),
        next_test="Только при успехе проверить качество решения задач против дополнительных токенов при равном времени.",
    )


def draft():
    name = "dj-documents.csv"
    arms = paired(
        name,
        "arm",
        ["aligned", "serial"],
        ["domain", "index"],
        {"gsm": 24, "arc": 24, "human": 24, "mbpp": 24},
    )
    for key, row in arms["aligned"].items():
        ref = arms["serial"][key]
        if (
            row["length"] != ref["length"]
            or row["total"] != ref["total_arm"]
            or any(int(row[k]) for k in ("diff", "visible", "logits", "kv"))
        ):
            raise ValueError(f"{name}: output or reference mismatch for {key}")
    elapsed = {
        label: fsum(float(r["total_arm"]) for r in arm.values())
        for label, arm in arms.items()
    }
    return dict(
        candidate=elapsed["aligned"],
        baseline=elapsed["serial"],
        cost=elapsed["aligned"],
        baseline_cost=elapsed["serial"],
        n=len(arms["serial"]),
        evidence=(
            f"{name}, один поток CPU. Сумма секунд вызовов с префиксом и обеими сетями. "
            "Вариант aligned совпал с serial по токенам, хешам логитов и KV. "
            "Только одна пара моделей и 16 позиций. Правильность решений не измерялась."
        ),
        next_test="Только при ускорении повторить сравнение с более длинным выводом и другой парой сетей.",
    )


def batch():
    name = "do-documents.csv"
    questions = rows(name)
    if len(questions) != 256 or len({r["document"] for r in questions}) != 256:
        raise ValueError(f"{name}: inconsistent cohort")

    def flips(method):
        return sum(
            (r[method + "0_letter"] == r["gold"])
            != (r[method + "1_letter"] == r["gold"])
            for r in questions
        )

    return dict(
        candidate=flips("local"),
        baseline=flips("base"),
        cost=2,
        baseline_cost=2,
        n=len(questions),
        evidence=(
            f"{name}. Две раскладки на вопрос для каждого метода. "
            "Стоимость в числе проверок. Этот показатель не измеряет скорость или точность."
        ),
        next_test="Отложить как инженерную проверку воспроизводимости независимо от размера эффекта.",
    )


if __name__ == "__main__":
    if os.environ["CONTROL_STAGE"] != "pilot":
        sys.exit(
            "Archive only. Scaling and replication require fresh, independent data."
        )
    result = {
        "status": "complete",
        **{"loop": loop, "draft": draft, "batch": batch}[sys.argv[1]](),
    }
    with Path(os.environ["CONTROL_RESULT"]).open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False)
        output.write("\n")
