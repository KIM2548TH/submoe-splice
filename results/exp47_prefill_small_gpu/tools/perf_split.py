# perf_split.py LOG : GPU op time of the last request, prefill (all full ubatches) and decode apart, grouped by model part
import re,collections,sys
L=open(sys.argv[1],errors="replace").read().split("\n"); a=[i for i,l in enumerate(L) if "launch_slot_" in l][-1]
q=[i for i in range(a,len(L)) if "prompt processing, n_tokens" in L[i]][-1]
G=lambda k:"expert MUL_MAT_ID" if k.startswith("MUL_MAT_ID") else "attention core (10 layers)" if "FLASH" in k else "DeltaNet core (30 layers)" if "GATED_DELTA" in k or "SSM" in k else "sparse-attn indexer" if "INDEXER" in k or "TOP_K" in k else "hyper-connection ops" if "HC_" in k else "plain matmul (projections/router/shared expert/HC/head)" if k.startswith("MUL_MAT") else "small ops"
def seg(x,y,n,div):
    c=collections.Counter(); d=collections.Counter(); r=collections.Counter()
    for l in L[x:y]:
        m=re.match(r"(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us",l)
        if m: c[G(m[1])]+=float(m[4]); d[m[1]]+=float(m[4]); r[m[1]]+=int(m[2])
    t=sum(c.values()); print("==",n,round(t/1e3/div,2),"ms GPU per unit"); [print(f"  {v/1e3/div:9.2f} ms {100*v/t:5.1f}% {k}") for k,v in c.most_common()]; return d,r
n=sum("prompt processing, n_tokens" in l for l in L[a:q+1]); seg(a,q,f"prefill, per ubatch ({n})",n)
d,r=seg(q,len(L),"decode, per token (64)",64); print("-- decode top ops"); [print(f"  {v/1e3/64:8.3f} ms/token {r[k]:6d}x {k[:125]}") for k,v in d.most_common(26)]
for l in L[a:]:
    if "eval time" in l: print(l[60:200])
