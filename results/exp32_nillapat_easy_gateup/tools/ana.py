# ana.py OUTDIR REF_RUN : PPL per run, paired bootstrap over chunks vs reference (percent PPL change, 95% CI), read cost
import glob,json,math,random,sys,os
D,ref=sys.argv[1:3]; R={}
for f in sorted(glob.glob(D+'/*.jsonl')):
    for l in open(f): j=json.loads(l); R[os.path.basename(f)[:-6]+'/'+j['run']]=j
BP=json.load(open(D+'/bpw.json'))
random.seed(0); b=R.get(ref)
def cmp(a,b,s):
    d=[(x-y)/511 for x,y in zip(a[s+'_nll'],b[s+'_nll'])]; n=len(d); bs=sorted(sum(random.choices(d,k=n))/n for _ in range(4000)); p=lambda x:100*(math.exp(x)-1)
    return f'{p(sum(d)/n):+5.1f} [{p(bs[100]):+.1f},{p(bs[3899]):+.1f}]'
print(f"{'run':26}{'skip%':>6}{'eff':>6}  EN     PY     TH      vs {ref}: EN | PY | TH")
for k,j in R.items():
    m=BP.get(k.split('/')[0]); s=j['skip_pct']/100; e=(m[0]+(1-s)*(m[1]+m[2]))/3 if m else float('nan')
    print(f"{k:26}{j['skip_pct']:6.1f}{e:6.2f} {j['en']:6.3f} {j['py']:6.3f} {j['th']:7.3f}  "+(' | '.join(cmp(j,b,s) for s in('en','py','th')) if b and k!=ref else ''))
