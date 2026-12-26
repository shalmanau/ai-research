"""No saved categorical or lexical features reach the main attention reader."""
from probe import *
from compare import *
import re
def content_hit(generation,r,language):
    # Favorable upper bound for trimming a generated response.
    s=norm(generation,language)
    def occurs(g):
        v=norm(g,language)
        if not v:return not s
        return (v in s) if language=='zh' else (' '+v+' ') in (' '+s+' ')
    return float(any(occurs(g) for g in r['answers']['text']))
def pair_indices(rows,src=None):
    """Same text, different gold answer. Deterministic cyclic permutation within a paragraph."""
    by_context=collections.defaultdict(list)
    for i,r in enumerate(rows):by_context[r['context']].append(i)
    for group in by_context.values():
        for j,i in enumerate(group):
            a=rows[i]
            gold={norm(s) for s in a['answers']['text']}
            for k in group[j+1:]+group[:j]:
                b=rows[k]
                if gold.isdisjoint(norm(s) for s in b['answers']['text']):
                    yield i,k;break
def controls(net,items,lang='en'):
    examples=[r[2] for r in items]
    scores=predict(net,items)
    baseline=[decode(s) for s in scores]
    cx=list(pair_indices(examples))
    def evalp(i,ab,j=None):
        a,b=ab
        return score_prediction(render(items[i],a,b),examples[i if j is None else j],lang)
    both=np.asarray([evalp(i,p) for i,p in enumerate(baseline)])
    true_left=[y[1][0] for y in items]
    # Given the gold first token only, how much is left for the end detector to decide?
    use_end=[(a,int(a+s[a:a+32,1].argmax())) if a>=0 else None for a,s in zip(true_left,scores)]
    end_known=[evalp(i,x) for i,x in enumerate(use_end) if true_left[i]>=0]
    start_only=[evalp(i,(a,a)) for i,a in enumerate(true_left) if a>=0]
    new=[];collide=[];new_true=[];independent=[]
    for i,k in cx:
        assert items[i][3]==items[k][3]
        new.append(evalp(i,baseline[k]))
        new_true.append(evalp(i,baseline[i]))
        # Keep the predictor's start, change end scores to the other question's.
        a=scores[i][:,0].argmax()
        independent.append(evalp(i,(a,a+scores[i][a:a+32,1].argmax())))
        b=a+scores[k][a:a+32,1].argmax()
        collide.append(evalp(i,(a,b)))
    return dict(n=len(items),valid_diagnostics=len(start_only),question_pairs=len(cx),full=both.mean(0).tolist(),leftoracle=np.mean(end_known,0).tolist(),single=np.mean(start_only,0).tolist(),paired=np.mean(new_true,0).tolist() if cx else None,
                swap=np.mean(new,0).tolist() if cx else None,swap_end=np.mean(collide,0).tolist() if cx else None,matched_end=np.mean(independent,0).tolist() if cx else None)
def lexrows(items,recipe):
    """Baseline boundary model given (optionally) first-token logits and surface features."""
    out=[]
    for (x,y,r,offsets,ids,p) in items:
        ctx=r['context']
        terms=set(re.findall(r'\w+',r['question'].casefold()))
        rows=[]
        for i,(l,k) in enumerate(offsets):
            w=ctx[l:k];v=w.strip()
            rows.append([i/len(offsets),min(i,4),min(len(offsets)-1-i,4),float(w.startswith(' ')),float(w.endswith(' ')),len(w),
                         v.isupper(),v.islower(),v.istitle(),v.isdigit(),v.isalpha(),v.isalnum(),v.casefold() in terms,
                         len(v)>0 and v[0] in string.punctuation,len(v)>0 and v[-1] in string.punctuation,
                         k<len(ctx) and ctx[k].isspace(),ctx[k:k+1] in ('.','!','?',',',';',':'),l>0 and ctx[l-1].isspace()])
        tf=t.tensor(rows,dtype=t.float32)
        if recipe=='lexlm':tf=t.cat((x[:,-1:],tf),1)
        out.append((tf,y,r,offsets,ids,p))
    return out
def cap_file(tag,split,root,kind):
    rows=examples(split,5000)
    d=json.load(gzip.open(Path(root)/(tag+'-'+split+'-'+kind+'.json.gz')))
    v=[]
    for r,(uid,s,ids) in zip(rows,d):
        assert r['id']==uid
        v.append([content_hit(s,r,lang_of(split)),len(ids),len(ids)==32])
    return np.mean(v,0)
