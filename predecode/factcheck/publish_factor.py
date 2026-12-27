"""Audit the recorded M status, or append a completed M result to an isolated copy of the project.

Only --capture reads the externally generated numeric archive and needs NumPy.
Import refreshes factor.md, decisions.csv and PUBLIC.sha256 after validating all graphs and inputs.
No network access or model inference.
"""

import argparse
import csv
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from factor_report import OUT, HASHES, MODES, NK, ND, WK, WD, calculate, digest, save

PAGE = Path("factor.md")
SMOKE = Path("factor_smoke.log")
NAMES = {
    "u8": "Исходный U8",
    "pair": "Две проекции целиком",
    NK: "Узкая сетка, вклад сохранён",
    ND: "Узкая сетка, вклад убран",
    WK: "Широкая сетка, вклад сохранён",
    WD: "Широкая сетка, вклад убран",
}
PREAMBLE = """# M. Что важнее у двух каналов с выбросами

В [опыте K](channel.md) одновременно сузилась сетка округления для остальных каналов и сохранился вклад двух выбросов без округления их активаций. В M эти два изменения разделены. Используются те же 1 024 пары QNLI, что в G, H и K. Это разбор механизма на известных данных.

"""
SOURCES = """[Как устроено сравнение](factor_methods.md) · [План](factor_plan.md) · [Исходники](factor_engine.py) · [Шесть проверенных графов](factor_smoke.log) · [Воспроизведение](README.md#проверить-вклад-двух-каналов-отдельно-от-шага-квантования)
"""


def technical():
    lines = SMOKE.read_text().splitlines()
    assert len(lines) == 8
    for m, line in zip(MODES, lines[1:-1], strict=True):
        name, size, sha = line.split()
        assert name == m and sha == HASHES[m]
        assert int(size) == {"u8": 110780501, "pair": 110778459}.get(name, 110812217)
    assert lines[-1].startswith("Technical run complete.")
    for path in ("factor_plan.sha256", "factor_code.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes()), name


def initial():
    return (
        PREAMBLE
        + """**В этой версии нет полной проверки M.** На коротком калибровочном пакете подтверждены сборка всех шести графов, хеши, форма выходов и повторяемость. Логиты этого пакета не сохранены. По такой технической пробе нельзя делать выводы о качестве и относительном вкладе этих двух изменений. Условия M не включены в таблицу результатов.

"""
        + SOURCES
    )


def decode(payload, name):
    return list(csv.DictReader(io.StringIO(payload[name].decode())))


def num(x, places=2, sign=False):
    return (
        format(float(x), ("+" if sign else "") + "." + str(places) + "f")
        .replace(".", ",")
        .replace("-", "−")
    )


def text(payload):
    decision = json.loads(payload["decision.json"])
    metrics = {r["mode"]: r for r in decode(payload, "metrics.csv")}
    diff = {(r["mode"], r["reference"]): r for r in decode(payload, "differences.csv")}
    errors = {
        (r["mode"], r["reference"], r["grouping"]): r for r in decode(payload, "errors_by_type.csv")
    }
    repeated = {(r["study"], r["mode"], r["grouping"]): r for r in decode(payload, "repeated.csv")}

    def interval(m, r):
        row = diff[m, r]
        d, lo, hi = [num(100 * float(row[name]), sign=True) for name in ("delta", "lo975", "hi975")]
        return f"{d} п.п., интервал от {lo} до {hi} п.п."

    good = lambda k: "выполнено" if decision[k] else "не выполнено"
    pieces = [
        PREAMBLE.rstrip(),
        f"""**Шаг сетки.** При сохранённом вкладе обоих каналов разность точности для узкой сетки относительно широкой составила {interval(NK,WK)} Условие M1 {good("M_scale")}.""",
        f"""**Вклад двух каналов.** При узкой сетке сохранение их вклада относительно его удаления дало разность {interval(NK,ND)} Условие M2 {good("M_contribution")}.""",
        "В таблице приведены правильные решения при нулевом пороге по 1 024 парам в двух группировках A и B. Меняются семь соседей, токены и позиция самой пары сохранены. Точность усреднена по двум группировкам. Столбец «Смен» показывает число пар, для которых ответы в A и B различаются.",
    ]
    table = [
        "| Вариант | Верно в A | Верно в B | Точность | Ложных «да» в A / B | Смен | CPU, мс на пару |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODES:
        r = metrics[m]
        table.append(
            f'| {NAMES[m]} | {r["correct_a"]} | {r["correct_b"]} | {num(100*float(r["accuracy"]))}% | {r["false_positive_a"]} / {r["false_positive_b"]} | {r["peers_changed"]} | {num(r["cpu_ms"],1)} |'
        )
    pieces.append("\n".join(table))
    pieces.append(
        f"Для графа K с двумя отдельными каналами разность относительно U8 равна {interval(NK,'u8')} Относительно двух восстановленных проекций целиком она равна {interval(NK,'pair')} Если вклад выделенных каналов полностью убрать, разность для узкой сетки относительно широкой составит {interval(ND,WD)}"
    )
    detail = []
    for s in ("A", "B"):
        r = errors[NK, "u8", s]
        detail.append(
            f'В {s} исправлено {r["fixed"]} ошибок и появилось {r["new_errors"]} новых, среди них ложных «да» — {r["new_false_positive"]}.'
        )
    pieces.append("**Новые ошибки относительно U8.** " + " ".join(detail))
    a, b = [repeated["G", m, s]["changed"] for m, s in (("u8", "A"), ("u8", "B"))]
    c, e = [repeated["G", "pair", s]["changed"] for s in ("A", "B")]
    f = repeated["K", NK, "A"]["changed"]
    pieces.append(
        f"**Повторяемость.** По сравнению с исходными измерениями G при совпадающих входах и файлах моделей U8 изменил {a} ответов в A и {b} в B. У двух восстановленных проекций соответствующие числа {c} и {e}. Для графа с двумя каналами в группировке A отличается {f} из 1 024 решений от измерения K на AMD. Эти расхождения сами по себе не показывают, какой вариант правильный."
    )
    elapsed = num(float(decision["wall_seconds"]) / 60, 1)
    peak = num(decision["peak_worker_MiB"], 0)
    pieces.append(
        f'**Затраты.** Оборудование {decision["cpu"]}. Всего {decision["workers"]} однопоточных рабочих процессов. Время серии {elapsed} мин, максимальная память одного процесса {peak} МиБ. На каждом пакете все шесть вариантов выполнялись в одном процессе, порядок определялся хешем. Нагрузка не контролировалась. Ускорение на другом оборудовании не оценивалось.'
    )
    pieces.extend(
        [
            SOURCES.strip(),
            "[Численные выходы](factor_results/raw.json.gz) · [По парам](factor_results/scores.tsv.gz) · [Метрики](factor_results/metrics.csv) · [Интервалы](factor_results/differences.csv) · [Ошибки](factor_results/errors_by_type.csv) · [Повторы](factor_results/repeated.csv) · [Время](factor_results/costs.csv) · [Решения](factor_results/decision.json)",
        ]
    )
    return "\n\n".join(pieces) + "\n"


def run(*names):
    subprocess.run([sys.executable, "-B", "-S", *names], check=True)


def import_run(archive, expected):
    raw = Path(archive).read_bytes()
    signature = digest(raw)
    if expected is not None and expected != signature:
        raise ValueError(f"archive SHA-256 mismatch, actual {signature}")
    if OUT.exists() and not (OUT / "raw.json.gz").is_file():
        raise FileExistsError("choose a separate copy of the project for a new result")
    if OUT.exists() and digest((OUT / "raw.json.gz").read_bytes()) != signature:
        raise FileExistsError("a different complete result already exists")
    if not OUT.exists() and PAGE.read_text() != initial():
        raise ValueError("the existing status page was edited, use a fresh copy")
    outputs = calculate(json.loads(gzip.decompress(raw)), True)
    outputs["raw.json.gz"] = raw
    outputs["files.json"] = save({k: digest(v) for k, v in outputs.items()})
    page = text(outputs)
    if OUT.exists():
        for name, value in outputs.items():
            assert (OUT / name).read_bytes() == value, name
    else:
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="checked_") as folder:
            target = Path(folder) / "data"
            target.mkdir()
            for name, value in outputs.items():
                (target / name).write_bytes(value)
            target.rename(OUT)
    PAGE.write_text(page)
    run("factor_report.py")
    run("decisions.py", "--write")
    run("release_check.py", "--write")
    run("verify_all.py")
    print("M archive SHA-256", signature)
    print("Updated PUBLIC.sha256 digest", digest(Path("PUBLIC.sha256").read_bytes()))


def check_page():
    if OUT.is_dir():
        files = json.loads((OUT / "files.json").read_text())
        data = {}
        for name, expected in files.items():
            assert Path(name).name == name
            data[name] = (OUT / name).read_bytes()
            assert digest(data[name]) == expected
        expected = text(data)
    else:
        expected = initial()
    assert PAGE.read_text() == expected
    print("Verified M report. Complete archive present:", OUT.is_dir())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--capture", type=Path, help="append a verified cpu_factor.json.gz archive")
    group.add_argument("--initialize", action="store_true", help="write a missing initial status page")
    p.add_argument("--expect", help="optional expected archive SHA-256")
    args = p.parse_args()
    if args.expect and not args.capture:
        p.error("--expect requires --capture")
    technical()
    if args.capture:
        import_run(args.capture, args.expect)
    elif args.initialize:
        if OUT.exists() or PAGE.exists():
            p.error("initialization requires an unused destination")
        with PAGE.open("x") as f:
            f.write(initial())
    check_page()
