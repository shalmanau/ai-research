"""Generate an offline reader from the held-out count tables (stdlib only)."""
import csv
import json
from pathlib import Path

OUT=Path("results")
FIELDS=["n","n_bad","budget","n_found","n_answers","n_bad_answers","caught_answers","words_read",
        "words_total","word_budget","word_n","words_in_prefix","word_n_found","word_caught_answers"]

def data():
    result={}
    for split in ("ragtest","franktest"):
        with open(OUT/f"{split}_metrics.csv",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key=f"{r['task']}-{round(100*float(r['fraction']))}"
                result.setdefault(key,{})[r["method"]]={k:int(r[k]) for k in FIELDS}
    return result

def render(path="dashboard.html"):
    template=Path("dashboard_template.html").read_text()
    Path(path).write_text(template.replace("/*DATA*/",json.dumps(data(),separators=(",",":"))))
if __name__=="__main__":
    render()
