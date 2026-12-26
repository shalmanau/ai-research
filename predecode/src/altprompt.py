# Two human-written demonstrations, no SQuAD or NQ text.
def encode(m,row):
    ctx=row['context'];question=row['question']
    tk=m.tok
    enc=lambda s:tk.encode(s,add_special_tokens=False).ids
    before=enc("Read each passage and answer the question using the exact words of the passage.\n\nPassage: The festival started in Palermo and ended in Bari.\nQuestion: Where did the festival begin?\nAnswer: Palermo\n\nPassage: John keeps a photograph of the old railway station.\nQuestion: What does the photo show?\nAnswer: the old railway station\n\nPassage:")
    body=tk.encode(" "+ctx,add_special_tokens=False)
    sep=enc('\nQuestion:')
    ask=enc(' '+question)
    end=enc('\nAnswer:')
    ids=before+body.ids+sep+ask+end
    i=len(before);j=i+len(body.ids);a=j+len(sep)
    return dict(ids=ids,ix=[i,j,a,a+len(ask)-1,len(ids)-1],offsets=[(max(0,l-1),max(0,r-1)) for l,r in body.offsets],uid=row['id'])
