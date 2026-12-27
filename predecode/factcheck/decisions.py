"""Generate the compact index of prespecified decisions. This is not a family-wise statistical test."""

import argparse
import csv
import io
import json
from pathlib import Path


def data(name):
    return json.loads(Path(name).read_text())


def difference(path, method, reference, metric, task=None):
    with Path(path).open(encoding="utf-8") as f:
        selected = [
            r
            for r in csv.DictReader(f)
            if r["method"] == method
            and r["reference"] == reference
            and r["metric"] == metric
            and (task is None or r["task"] == task)
        ]
    assert len(selected) == 1
    return selected[0]


def index():
    rows = []

    def add(test, scope, check, result, plan, trace):
        assert isinstance(result, bool)
        assert Path(plan).is_file() and Path(trace).is_file()
        rows.append(
            dict(test=test, scope=scope, criterion=check, met=int(result), plan=plan, evidence=trace)
        )

    p = "results/pilot.json"
    d = data(p)
    add("A", "pilot", "Порог прироста полноты для пар опорных слов", d["gate_A"], "preregistration.md", p)
    assert d["primary"] == "B" and d["best_simple"] == "one"
    add(
        "B",
        "pilot",
        "Обученная очередь опередила лучший простой вариант",
        d["first_error_vs_best"] > 0,
        "queue_plan.md",
        p,
    )
    r = "results/ragtest_differences.csv"
    f = "results/franktest_differences.csv"
    b = difference(r, "first_error", d["best_simple"], "answer_recall", "macro")
    external = difference(f, "first_error", d["best_simple"], "answer_recall", "macro")
    add(
        "B",
        "test",
        "Обученная очередь, RAGTruth и направление по FRANK",
        float(b["delta"]) >= 0.03 and float(b["lo"]) > 0 and float(external["delta"]) >= 0,
        "queue_plan.md",
        r,
    )
    ls = "listing_results/test_differences.csv"
    control = difference(ls, "ternary", "binary", "recall")
    surface = difference(ls, "ternary", "surface", "recall")
    null = difference(ls, "ternary", "binary", "null_recall")
    passes = lambda z, minimum: float(z["delta"]) >= minimum and float(z["lo95"]) > 0
    add(
        "C1",
        "test",
        "Отдельное неизвестное состояние поля против двоичного правила",
        passes(control, 0.03),
        "listings_plan.md",
        ls,
    )
    add(
        "C2",
        "test",
        "Сопоставление утверждений с полями против поверхностных признаков",
        passes(surface, 0.05),
        "listings_plan.md",
        ls,
    )
    add(
        "C3",
        "secondary",
        "Ошибки о пропусках, прирост и сохранение общей полноты",
        passes(null, 0.10) and float(control["delta"]) >= -0.03,
        "listings_plan.md",
        ls,
    )

    def direct(test, check, plan, path, key, scope="test"):
        add(test, scope, check, data(path)[key], plan, path)

    direct(
        "D1",
        "Расхождения одного S8 на двух CPU",
        "portability_plan.md",
        "portability/decision.json",
        "s8_threshold_reached",
    )
    direct(
        "D2",
        "Сближение с FP32 при включении параметра точности",
        "precision_plan.md",
        "portability/precision_decision.json",
        "restored",
    )
    panel = "multi_results/decision.json"
    add(
        "E",
        "test",
        "Перенос между разными типами задач в панели",
        data(panel)["panel"]["replicated"],
        "multi_plan.md",
        panel,
    )
    for code, key, text in (
        ("F1", "F1_peers", "Практический размер эффекта соседних пар в U8"),
        ("F2", "F2_pair", "Восстановление двух проекций в U8 при выборе с FP32"),
        ("F2a", "selection", "Сравнение с выбором по размеру и ошибкам весов"),
    ):
        direct(
            code,
            text,
            "batch_plan.md",
            "batch_results/decision.json",
            "selection_advantage" if key == "selection" else key,
        )
    direct(
        "F3",
        "Отбор на проверку по расхождениям против обоих контролей",
        "batch_review_plan.md",
        "batch_results/review_decision.json",
        "F3_review_advantage",
        "secondary",
    )
    for code, key, text in (
        ("G1", "G1_pair", "Две группы, выбранные без FP32 по устойчивости"),
        ("G1a", "G1_selection_advantage", "Выбор без FP32 против двух альтернатив"),
        ("G2", "G2_all", "Восстановление всех вещественных входов умножений"),
    ):
        direct(code, text, "quant_plan.md", "quant_results/decision.json", key)
    direct(
        "H1",
        "Польза двух проекций после отдельной настройки порогов точности",
        "fixed_plan.md",
        "fixed_results/decision.json",
        "H1_accuracy",
    )
    direct(
        "H2",
        "Чувствительность и частота ложных подтверждений при переносе порогов",
        "fixed_plan.md",
        "fixed_results/decision.json",
        "H2_sensitivity",
    )
    direct(
        "I",
        "Точность выдачи 74 ответов в WikiQA против исходной U8",
        "wiki_plan.md",
        "wiki_results/decision.json",
        "I_transfer",
    )
    direct(
        "Ia",
        "Преимущество также над двумя альтернативами на WikiQA",
        "wiki_plan.md",
        "wiki_results/decision.json",
        "I_superior",
        "secondary",
    )
    for code, key, check in (
        ("I2", "practical", "Учёт всех соперников вместо максимального логита"),
        ("I2a", "beats_runner_up", "Также превосходство над разностью с ближайшим соперником"),
    ):
        direct(code, check, "question_transfer_plan.md", "question_transfer.json", key, "exploratory")
    direct(
        "J1",
        "Совпадение первых двух групп по искажению с известным выбором F",
        "activation_plan.md",
        "activation_results/decision.json",
        "J_top_two",
        "diagnostic",
    )
    direct(
        "J2",
        "Корреляция с влиянием на логиты для остальных групп",
        "activation_plan.md",
        "activation_results/decision.json",
        "J_remaining",
        "diagnostic",
    )
    for key, text in (
        ("K1", "Один канал на каждую из двух проекций"),
        ("K1_selection", "Преимущество выбора по максимуму против контрольного канала"),
        ("K8", "Восемь каналов на каждую из двух проекций"),
    ):
        result = data("channel_results/decision.json")[key]
        if result is not None:
            add(key, "secondary", text, result, "channel_plan.md", "channel_results/decision.json")
    direct(
        "L",
        "Поиск двух проекций и каналов на вымышленных и новых входах",
        "locate_plan.md",
        "locate_results/decision.json",
        "L_localized",
        "diagnostic",
    )
    if Path("factor_results").is_dir():
        for code, key, check in (
            ("M1", "M_scale", "Сужение сетки при сохранённом вкладе канала"),
            ("M2", "M_contribution", "Сохранение вклада канала при узкой сетке"),
        ):
            direct(code, check, "factor_plan.md", "factor_results/decision.json", key, "diagnostic")
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = index()
    output = io.StringIO()
    w = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    dest = Path("decisions.csv")
    if args.write:
        dest.write_text(output.getvalue())
    assert dest.read_text() == output.getvalue()
    print("Verified", len(rows), "decision records.")
