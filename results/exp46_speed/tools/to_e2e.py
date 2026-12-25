# kernel speedups -> whole-model decode estimate. Expert share comes from T2 full vs HALF (experts on the 9950X, RX 9070 XT for the rest).
import json,re,glob,os
k={}
for f in glob.glob(os.path.dirname(os.path.abspath(__file__))+'/../cpu_*.log'):
    n=os.path.basename(f)
    for l in open(f):
        if l.startswith('{'):
            d=json.loads(l); k[('amd' if '-amd-' in n else 'intel',re.search('exp46.',n)[0],d['threads'],d.get('tokens_per_expert',1),d['mode'].split(' ')[0])]=d['speedup_vs_dense']
sh={'b1':2*(1-44.85/54.7),'b8':2*(1-106.85/149.55)}; print('expert share',sh)
def e(r): return {n:f'{100*(1/(1-f*(1-1/r))-1):+.1f}%' for n,f in sh.items()}
for q in (('amd','exp46e',8,1,'dual22_ideal'),('amd','exp46e',8,1,'triple22_ideal'),('amd','exp46e',8,1,'dual35_ideal'),('amd','exp46e',8,1,'triple35_ideal'),('intel','exp46e',8,1,'triple35_ideal'),('intel','exp46h',8,1,'dual35'),('intel','exp46h',8,1,'sel44'),('intel','exp46h',8,1,'sel44_fp')): print(q,k[q],e(k[q]))
for name,t in (('triple as designed',[v for q,v in k.items() if q[4].startswith('triple') and 'nested' not in q[4]]),('dual35',[v for q,v in k.items() if q[4] in('dual35','dual35_ideal')]),('up_only22',[v for q,v in k.items() if q[4]=='up_only22'])): print(name,'n',len(t),'min',min(t),'max',max(t))
