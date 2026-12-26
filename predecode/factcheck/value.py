"""Value of catching one error in a new answer versus further errors in a known one."""
import csv
from pathlib import Path
import sys

def compare(d_a,d_s):
    if d_a==d_s==0:
        return "tie",""
    if d_a*d_s>=0:
        return ("one" if max(d_a,d_s)>0 else "raw"),""
    return ("one_then_raw" if d_a>0 else "raw_then_one"),round(d_a/(d_a-d_s),6)

def main():
    rows=[]
    for split in ("ragtest","franktest"):
        with (Path("results")/f"{split}_metrics.csv").open(encoding="utf-8") as f:
            val={(r["task"],r["method"]):r for r in csv.DictReader(f) if float(r["fraction"])==.1}
        for task in sorted({k[0] for k in val}):
            for signal in ("base","lexical_full","tiny"):
                raw=val[task,signal]
                alt=val[task,"one" if signal=="base" else signal+"_one"]
                for unit in ("sentences","words"):
                    prefix="word_" if unit=="words" else ""
                    change=lambda k:int(alt[prefix+k])-int(raw[prefix+k])
                    a,s=change("caught_answers"),change("n_found")
                    policy,t=compare(a,s)
                    rows.append(dict(split=split,task=task,signal=signal,budget_unit=unit,
                                     answer_change=a,sentence_change=s,
                                     value_change_at_25pct=.75*a+.25*s,
                                     value_change_at_50pct=.5*a+.5*s,
                                     preferred_as_lambda_grows=policy,break_even_lambda=t))
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
if __name__=="__main__":
    main()
