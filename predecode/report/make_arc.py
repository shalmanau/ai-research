"""Build the portable DO demo using three paraphrased questions and the saved measurements."""
import gzip,json,csv
from pathlib import Path
q={
 1461: ['Mercury_SC_401289','В чём измеряют длину?',['метры','градусы','миллилитры','атмосферы'],'A'],
 746: ['NYSEDREGENTS_2016_4_19','Какое свойство предмета описывает слово «гладкий»?',['цвет','запах','размер','фактура поверхности'],'D'],
 1894: ['Mercury_SC_401314','Чем Луна отличается от Земли?',['суше','больше','тяжелее','ярче'],'A']}
def make():
    d=json.loads(gzip.decompress(Path('data/dolocal/do-69.json.gz').read_bytes()))
    first=d['runs'][:16]
    examples=[]
    for id,(name,text,choices,gold) in q.items():
        row=next(x for x in first if x['document']==id)
        assert row['gold']==gold
        for arm in row['arms'].values():
            assert d['letters']['ABCD'.index(arm['letter'])]==arm['raw']['token']
        assert row['arms']['local0']['raw']['hash']==row['arms']['local1']['raw']['hash']
        assert row['arms']['base0']['letter']!=row['arms']['base1']['letter']
        examples.append(dict(id=id,name=name,text=text,choices=choices,gold=gold,slot=row['index']%8,
            peers=[[item['document'] for item in sorted(first,key=lambda z:z['index']%8)
                if item['arms'][mode]['group']==row['arms'][mode]['group']] for mode in ('base0','base1')],
            scores={k:[a['letter'],a['logits'],a['raw']['hash']] for k,a in row['arms'].items()}))
    template=Path('report/arc.template').read_text()
    stats=list(csv.DictReader(Path('results/do-summary.csv').open()))
    assert [(r['a'],r['b']) for r in stats[:2]]==[('base0','base1'),('local0','local1')]
    template=template.replace('EXAMPLES_JSON',json.dumps(examples,ensure_ascii=False))
    for label,idx,key in [('N_LETTERS',0,'letter_changed'),('N_GRADES',0,'grade_changed'),('N_BAD',0,'broken'),('N_GOOD',0,'fixed'),('N_LOCAL',1,'grade_changed'),('N_HASH',1,'hash_changed')]:
        template=template.replace(label,stats[idx][key])
    Path('report/arc.html').write_text(template)
if __name__=='__main__':make()
