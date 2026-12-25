# pairfull.py A.json B.json : paired bootstrap of the full exam (macro over 5 tasks), numpy
import json,sys,numpy as np
G=lambda k:"mmlu" if k.startswith("mmlu") else k.split("::")[0]
x,y=(json.load(open(p))["bin"] for p in sys.argv[1:3]); assert x.keys()==y.keys(); B={}
for k in sorted(x): B.setdefault(G(k),[]).append(x[k]-y[k])
r=np.random.default_rng(0); N=4000; t=np.zeros(N); mic=0
for g,v in B.items():
    v=np.array(v,float); n=len(v); c=np.array([(v==-1).sum(),(v==0).sum(),(v==1).sum()]); s=r.multinomial(n,c/n,N); t+=20*(s[:,2]-s[:,0])/n
    print(f"{g:14} n={n:6} {100*v.mean():+.2f} better={c[2]} worse={c[0]}")
p=sum(20*np.mean(v) for v in B.values()); lo=(t<=0).mean(); print(f"macro {p:+.2f} [{np.percentile(t,2.5):+.2f},{np.percentile(t,97.5):+.2f}] p={2*min(lo,1-lo):.3f}")
