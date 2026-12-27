"""Opt-in controller for Transformers 4.57.6 and 5.27.1, greedy single sequence prompt lookup.
Uses the actual installed prompt lookup generator and its own round boundaries.
The scoped adapter changes one model instance only. Don't share that instance concurrently.
"""
import contextlib,copy
import torch
from guard.certificate import Guard,spine,unspine
from guard.cliff import safe_chain

class CheckedLookup:
    # Transformers 5 checks these two fields before it calls get_candidates.
    requires_model_outputs=False
    @property
    def num_drafting_tokens(self):
        return self.actual.num_output_tokens
    def __init__(self,actual,reference_width,input_ids):
        if type(actual).__name__!='PromptLookupCandidateGenerator':raise TypeError('only prompt lookup supported')
        if input_ids.shape[0]!=1:raise ValueError('one request')
        if getattr(actual,'logits_processor',None):raise ValueError('requires an empty score processor list')
        if not 1<=reference_width<=actual.num_output_tokens:raise ValueError('reference width')
        self.actual=actual
        self.shadow=copy.copy(actual)
        self.shadow.num_output_tokens=reference_width
        self.prompt=input_ids.clone();self.offset=input_ids.shape[1];self.repairs=0
        self.drafts=0;self.proposals=0
        self.control=Guard(self._base,actual.num_output_tokens,actual.max_length-self.offset,initial=0,cap=None,
                           eos=actual.eos_token_id.reshape(-1).tolist())
    def _base(self,words):
        x=self.prompt
        if words:x=torch.cat((x,x.new_tensor([words])),dim=1)
        cand,_=self.shadow.get_candidates(x)
        return spine(cand[0,x.shape[1]:].tolist())
    def get_candidates(self,input_ids):
        g=self.control
        if input_ids.shape[1]!=self.offset+len(g.y):raise RuntimeError('assisted callback order changed')
        cand,_=self.actual.get_candidates(input_ids)
        # Exclude an unusable last guess. The verifier emits the bonus/correction itself.
        q=spine(cand[0,input_ids.shape[1]:self.actual.max_length-1].tolist())
        selected=g.plan(safe_chain(g,q))
        self.repairs+=int(q!=selected)
        words=unspine(selected);self.drafts+=len(words);self.proposals+=1
        return (torch.cat((input_ids,input_ids.new_tensor([words])),dim=1) if words else input_ids), None
    def update_candidate_strategy(self,input_ids,scores,num_matches):
        g=self.control
        new=input_ids[0,self.offset+len(g.y):].tolist()
        g.commit(new)
        self.actual.update_candidate_strategy(input_ids,scores,num_matches)

@contextlib.contextmanager
def protect_lookup(model,reference_width):
    """Call model.generate with greedy PLD inside this context. Holds a single-request audit."""
    if getattr(model.config,'is_encoder_decoder',True):raise ValueError('decoder-only model required')
    original=model._get_candidate_generator;attribute='_get_candidate_generator'
    prior=model.__dict__.get(attribute,None);reports=[]
    def factory(*args,**kwargs):
        config=kwargs['generation_config']
        if config.num_beams!=1 or config.do_sample or kwargs.get('assistant_model') is not None:
            raise ValueError('expected deterministic single-beam lookup')
        checked=CheckedLookup(original(*args,**kwargs),reference_width,kwargs['input_ids'])
        reports.append(checked)
        return checked
    try:
        setattr(model,attribute,factory)
        yield reports
    finally:
        if prior is not None:setattr(model,attribute,prior)
        else:delattr(model,attribute)
