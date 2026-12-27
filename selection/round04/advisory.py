"""Signed pre-flight evaluation. No training jobs or campaign are registered."""
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from research_control import policy as P, votes as V

PANELS = ("r1","r2","r3")
TARGET = (
    "Ищем новую воспроизводимую способность или общий механизм с существенным эффектом. "
    "Проверка должна отличить его от сильной альтернативы и от улучшения вспомогательного числа. "
    "Учитывай стоимость проверки на имеющихся данных, доступность разметки и ценность даже при полном успехе. "
    "Назови решающий контроль. Оценки ресурсов приблизительны. Пилот может опровергнуть идею, а для подтверждения иногда нужен второй опыт. "
    "Идёт только отбор. Решение run означает рекомендацию к пилоту, без выделения времени. "
    "Руководитель вправе рекомендовать до двух тем из всех 54, в reason укажи приоритет каждой рекомендации."
)

def subset(group):
    cards=P.read(HERE/"cards.json")
    refs=P.read(HERE/"sources.json")
    P.require(len(cards)==len(refs)==54,"Count")
    out=[]
    for i,c in enumerate(cards):
        if group=="lead" or i%3==PANELS.index(group):
            out.append({**c,**refs[c["id"]]})
    return dict(parallel=2,topics=out,objective=TARGET)

def request(group, key, expiry):
    role="director" if group=="lead" else "reviewer"
    plan=subset(group)
    pkt=dict(scope="round04/advisory/"+group, keys={role:key}, role=role,
             expires_at=expiry, brief=V.BRIEF[role], plan=plan,states=P.initial(plan))
    if role=="director":
        all_reviews={}
        signatures={}
        keys={key}
        for g in PANELS:
            opinions=verify(g)
            P.require(not (set(opinions)&set(all_reviews)),"overlap")
            all_reviews.update(opinions)
            signatures[g]=P.digest(P.read(HERE/(g+".vote")))
            keys.add(P.read(HERE/(g+".json"))["keys"]["reviewer"])
        P.require(len(keys)==4,"Key reuse")
        P.review_verdict(pkt["states"],all_reviews)
        pkt.update(review=all_reviews,review_digests=signatures)
    return pkt

def verify(group):
    p=P.read(HERE/(group+".json"))
    role=p["role"]
    key=V.public_key(p["keys"][role])
    P.require(p==request(group,key,p["expires_at"]),"Changed packet")
    items=V.verify(p,P.read(HERE/(group+".vote")),HERE)
    if role=="reviewer":
        P.review_verdict(p["states"],items)
    else:
        P.allocation(p["plan"],p["states"],p["review"],items)
    return items

if __name__=="__main__":
    if len(sys.argv)==1:
        print({k:v["reason"] for k,v in verify("lead").items() if v["action"]=="run"})
    else:
        g=sys.argv[1]
        P.require(g in (*PANELS,"lead"),"group")
        pub=PROJECT/".control"/"keys"/f"four-{g}.pub"
        V.publish(HERE/(g+".json"),request(g,V.public_key(pub.read_text()),int(time.time())+1800))
