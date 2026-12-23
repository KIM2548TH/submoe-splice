# lmq.py capture BIN | lmq.py replay SCORES.txt OUT.json : the Exp 23/28 1,885-question suite (lm-eval 0.4.13, same tasks, limits, 0-shot) with scoring done outside
import sys,struct,json,logging
import lm_eval
from lm_eval.api.model import TemplateLM
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
d=snapshot_download("Qwen/Qwen4-35B-A3B",allow_patterns=["tokenizer*","tokenizer-compat/*","config.json"])
class L(TemplateLM):
    def __init__(s,mode,p):
        super().__init__(); s.t=AutoTokenizer.from_pretrained(d,subfolder="tokenizer-compat"); s.mode=mode; s.n=0
        if mode=='capture': s.f=open(p,'wb')
        else: s.r=[l.split() for l in open(p)]
    @property
    def eot_token_id(s): return s.t.eos_token_id
    @property
    def tokenizer_name(s): return 'qwen4'
    def tok_encode(s,x,**k): return s.t.encode(x,add_special_tokens=False)
    def loglikelihood_rolling(s,*a,**k): raise NotImplementedError
    def generate_until(s,*a,**k): raise NotImplementedError
    def _loglikelihood_tokens(s,reqs,**k):
        o=[]
        for _,c,d in reqs:
            if s.mode=='capture': s.f.write(struct.pack(f'<II{len(c)+len(d)}I',len(c),len(d),*c,*d)); o.append((0.0,False))
            else: v=s.r[s.n]; assert int(v[0])==len(c) and int(v[1])==len(d); o.append((float(v[2]),v[3]=='1'))
            s.n+=1
        return o
logging.disable(logging.WARNING)
m=L(sys.argv[1],sys.argv[2]); R={}
for tasks,lim in((["arc_challenge","winogrande"],500),(["hellaswag"],300),(["boolq"],300),(["mmlu"],5)):
    r=lm_eval.simple_evaluate(model=m,tasks=tasks,num_fewshot=0,limit=lim,log_samples=True,bootstrap_iters=0)
    for t,sl in r['samples'].items():
        for x in sl: R[f"{t}::{x['doc_id']}"]=int(round(float(x['acc_norm' if t in ('arc_challenge','hellaswag') else 'acc'])))
print('requests',m.n,'questions',len(R))
if sys.argv[1]=='replay':
    g={'arc_challenge':[],'winogrande':[],'hellaswag':[],'boolq':[],'mmlu':[]}
    for k,v in R.items(): g['mmlu' if k.startswith('mmlu') else k.split('::')[0]].append(v)
    s={k:round(100*sum(v)/len(v),2) for k,v in g.items()}; s['macro']=round(sum(s.values())/5,2); s['micro']=round(100*sum(R.values())/len(R),2); print(sys.argv[2],s); json.dump({'summary':s,'bin':R},open(sys.argv[3],'w'))
else: m.f.close()
