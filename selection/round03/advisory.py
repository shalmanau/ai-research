"""Advisory use of research_control. No campaign, training or job execution."""
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from research_control import policy as P, votes as V

def plan():
    rows = P.read(HERE/"cards.json")
    research = P.read(HERE/"dossiers.json")
    P.fields(research, "A B C D E")
    items = [dict(id=r["id"], question=r["hypothesis"], proposal=r["test"],
                  evidence=research[r["id"]]) for r in rows]
    return dict(parallel=2, topics=items, objective=(
        "Оценить пять заявок. Цель — новая воспроизводимая возможность либо общий механизм "
        "на реальных задачах при сопоставимых полных затратах. Нужен доступный решающий тест. "
        "Отдели потенциальную значимость вопроса от того, что докажет предложенный опыт. "
        "Это оценка без запуска. run только рекомендует пилот, до двух направлений. "
        "Реальное вычислительное время не выделяется."))

def request(role, keys, expiry):
    p = plan()
    r = dict(role=role, keys=keys, expires_at=expiry, brief=V.BRIEF[role],
             scope="round03/advisory", plan=p, states=P.initial(p))
    if role=="director":
        r["review"] = verify("reviewer")
        r["review_digest"] = P.digest(P.read(HERE/"reviewer.vote"))
    return r

def verify(role):
    pkt = P.read(HERE/f"{role}.json")
    keys = pkt["keys"]
    P.require(keys[role]==V.public_key(keys[role]),"key")
    if role=="director":
        V.check_keys(keys)
        prev = P.read(HERE/"reviewer.json")
        P.require(keys["reviewer"]==prev["keys"]["reviewer"],"changed key")
    P.require(pkt==request(role, keys, pkt["expires_at"]), "inconsistent request")
    data = V.verify(pkt, P.read(HERE/f"{role}.vote"), HERE)
    if role=="reviewer":
        P.review_verdict(pkt["states"],data)
    else:
        P.allocation(pkt["plan"],pkt["states"],pkt["review"],data)
    return data

if __name__=="__main__":
    if len(sys.argv)==1:
        print({k:v["action"] for k,v in verify("director").items()})
    else:
        role=sys.argv[1]
        P.require(role in P.ROLES,"role")
        pub=PROJECT/".control"/"keys"/f"three-{role}.pub"
        keys={role:V.public_key(pub.read_text())}
        if role=="director":
            keys.update(P.read(HERE/"reviewer.json")["keys"])
            V.check_keys(keys)
        V.publish(HERE/f"{role}.json",request(role,keys,int(time.time())+1800))
