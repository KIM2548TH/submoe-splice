# Exp 52: what one written step is spent on, with the expert cache and MTP on (Exp 47 had both off).
# prof.py MODEL OUT.jsonl N:CACHE:SHARE:LOGGER ...  N = words MTP guesses (0 = off), CACHE in MiB (0 = off), LOGGER 1 = GGML_VK_PERF_LOGGER (slows the run; take wall time from LOGGER 0).
import sys,json,subprocess,time,urllib.request,os,re,collections
H=os.path.expanduser('~/submoe_bench/e2e'); M,OUT=sys.argv[1:3]; U='http://127.0.0.1:8361'
PR=dict(code="Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.",thai="อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร")
def chat(p,n): return json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps({"messages":[{"role":"user","content":p}],"temperature":0,"seed":42,"max_tokens":n,"cache_prompt":False}).encode(),{'Content-Type':'application/json'}),timeout=600))
def kind(k):
    if 'MUL_MAT_ID' in k: return 'expert multiply'
    if 'MUL_MAT' in k: return 'plain multiply'
    if 'GATED_DELTA' in k: return 'DeltaNet core'
    if 'FLASH_ATTN' in k: return 'attention core'
    if 'HC_' in k: return 'hyper-connection ops'
    return 'small ops'
def ops(lines):
    i=max([j for j,l in enumerate(lines) if re.search(r'prompt (processing done|done)|prompt processing.*progress = 1\.0',l)],default=0); c=collections.Counter(); top=collections.Counter()
    for l in lines[i:]:
        m=re.match(r'(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us',l)
        if m: c[kind(m[1])]+=float(m[4])/1e3; top[m[1][:90]]+=float(m[4])/1e3
    return i,c,top
for spec in sys.argv[3:]:
    n,cache,share,lg=spec.split(':'); d=dict(n_max=int(n),cache_mib=int(cache),share=float(share),logger=int(lg)); f=open(f'{OUT}.{spec.replace(":","_")}.err','w'); T=time.time()
    a=[H+'/llama-server','-m',M,'-dev','Vulkan0','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','65536','-b','1024','-ub','1024','--reasoning','off','--jinja','-t','16','-np','1','--port','8361','-lm','none']
    if int(cache): a+=['--moe-cache-mib',cache,'--moe-cache-cpu-share',share]
    if int(n): a+=['--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max',n,'--spec-draft-p-min','0.0']
    e=dict(os.environ,LD_LIBRARY_PATH=H,GGML_VK_VISIBLE_DEVICES='0')
    if d['logger']: e['GGML_VK_PERF_LOGGER']='1'
    s=subprocess.Popen(a,stdout=f,stderr=f,env=e)
    try:
        for _ in range(400):
            if s.poll() is not None: raise RuntimeError('server ended')
            try: urllib.request.urlopen(U+'/health',timeout=1); break
            except OSError: time.sleep(.5)
        chat(PR['code'],128); chat(PR['thai'],64)
        for k,q in PR.items():
            time.sleep(.3); f.flush(); p0=os.path.getsize(f.name); t=chat(q,192)['timings']; time.sleep(.5)
            L=open(f.name,errors='replace').read()[0:]; L=open(f.name,'rb').read()[p0:].decode(errors='replace').split('\n'); st=t['predicted_n']-t.get('draft_n_accepted',0)
            r=dict(words=t['predicted_n'],steps=st,ms_step=round(t['predicted_ms']/st,2),tok_s=round(t['predicted_per_second'],2))
            if d['logger']:
                i,c,top=ops(L); r.update(decode_from_line=i,gpu_ms_step=round(sum(c.values())/st,2),parts={x:round(v/st,2) for x,v in c.most_common()},top={x:round(v/st,3) for x,v in top.most_common(12)})
            d[k]=r
    except Exception as x: d['err']=repr(x)[:300]
    finally: s.terminate(); s.wait()
    d['wall_s']=round(time.time()-T); open(OUT,'a').write(json.dumps(d)+'\n'); print(json.dumps({k:({a:b for a,b in v.items() if a!='top'} if isinstance(v,dict) else v) for k,v in d.items()}),flush=True)
print('ALLDONE',flush=True)
