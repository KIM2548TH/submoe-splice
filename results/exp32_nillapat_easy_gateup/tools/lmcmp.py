# paired bootstrap of the 5-benchmark macro accuracy (Exp 28 style: resample questions within each benchmark)
import glob,json,random,sys,os
D=sys.argv[1]; G=lambda k:'mmlu' if k.startswith('mmlu') else k.split('::')[0]
M={os.path.basename(f)[3:-12]:json.load(open(f))['bin'] for f in glob.glob(D+'/lm_*.scores.json')}; K=sorted(next(iter(M.values()))); B={}
for k in K: B.setdefault(G(k),[]).append(k)
random.seed(0); n=2000; I=[{g:random.choices(range(len(v)),k=len(v)) for g,v in B.items()} for _ in range(n)]
def cmp(a,b):
    d={g:[M[a][k]-M[b][k] for k in v] for g,v in B.items()}; m=lambda ix:20*sum(sum(d[g][i] for i in ix[g])/len(d[g]) for g in d)
    s=sorted(m(i) for i in I); p=100/5*sum(sum(v)/len(v) for v in d.values()); lo=sum(x<=0 for x in s)/n; return f'{p:+.2f}pp [{s[50]:+.2f},{s[1949]:+.2f}] p={2*min(lo,1-lo):.3f}'
for b in('Q4_K_S_base','IQ2_S_base','T2_base','K_base'):
    print('vs',b)
    for a in sorted(M):
        if a!=b: print(f'   {a:18}',cmp(a,b))
