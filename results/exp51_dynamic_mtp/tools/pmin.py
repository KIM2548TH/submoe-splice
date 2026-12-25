# Exp 51: does stopping MTP early when it is unsure (--spec-draft-p-min) beat a fixed draft length on a small card?
# pmin.py MODEL OUT.jsonl N:P[:CACHE:SHARE] ...  N = most words to guess, P = p-min; N=0 turns MTP off. LM=none loads the experts into RAM. Eight prompts of 256 words each, greedy.
import sys,json,subprocess,time,urllib.request,os,hashlib
H=os.path.expanduser('~/submoe_bench/e2e'); M,OUT=sys.argv[1:3]; U='http://127.0.0.1:8357'
PR=dict(code="Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.",
js="Write a JavaScript debounce and throttle library with comments and examples.",sql="Design a PostgreSQL schema for a library with books, members and loans, then write five useful queries.",
en="Explain how a refrigerator works to a curious teenager, step by step.",en2="Compare the causes of the First and the Second World War in a short essay.",
thai="อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร",thai2="เขียนเรื่องสั้นภาษาไทยเกี่ยวกับเด็กชายที่หลงทางในตลาดน้ำ",thai3="สรุปข้อดีข้อเสียของการติดโซลาร์เซลล์บนหลังคาบ้านในประเทศไทย")
def post(d): return json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=600))
def chat(p,n): return post({"messages":[{"role":"user","content":p}],"temperature":0,"seed":42,"max_tokens":n,"cache_prompt":False})
for spec in sys.argv[3:]:
    n,p,*x=spec.split(':'); cache,share=x or ('2100','0.90'); n=int(n); d=dict(n_max=n,p_min=float(p),cache_mib=int(cache),share=float(share),lm=os.environ.get('LM','auto'),start=time.strftime('%T')); T=time.time()
    a=[H+'/llama-server','-m',M,'-dev','Vulkan0','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','65536','-b','1024','-ub','1024','--reasoning','off','--jinja','-t','16','-np','1','--port','8357','--moe-cache-mib',cache,'--moe-cache-cpu-share',share,'-lm',os.environ.get('LM','auto')]
    if n: a+=['--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max',str(n),'--spec-draft-p-min',p]
    log=open(OUT+'.err','w'); s=subprocess.Popen(a,stdout=log,stderr=log,env=dict(os.environ,LD_LIBRARY_PATH=H,GGML_VK_VISIBLE_DEVICES='0'))
    try:
        for _ in range(400):
            if s.poll() is not None: raise RuntimeError('server ended: '+open(OUT+'.err',errors='replace').read()[-400:])
            try: urllib.request.urlopen(U+'/health',timeout=1); break
            except OSError: time.sleep(.5)
        d['load_s']=round(time.time()-T); chat(PR['code'],192); chat(PR['thai'],96); r={}
        for k,q in PR.items():
            o=chat(q,256); t=o['timings']; r[k]=dict(n=t['predicted_n'],ms=round(t['predicted_ms']),drafted=t.get('draft_n',0),accepted=t.get('draft_n_accepted',0),sha=hashlib.sha1(o['choices'][0]['message']['content'].encode()).hexdigest()[:8])
        for g,ks in dict(all=list(PR),code=['code','js','sql'],english=['en','en2'],thai=['thai','thai2','thai3']).items():
            N,ms,dr,ac=(sum(r[k][x] for k in ks) for x in ('n','ms','drafted','accepted')); d[g]=dict(tok_s=round(1e3*N/ms,2),ms_step=round(ms/(N-ac),2),words_step=round(N/(N-ac),3),hit=round(100*ac/dr,1) if dr else None)
        d['prompts']=r
    except Exception as e: d['err']=repr(e)[:500]
    finally: s.terminate(); s.wait()
    d['gpu']=subprocess.run(['nvidia-smi','--query-gpu=clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader','-i','0'],capture_output=True,text=True).stdout.strip()
    d['wall_s']=round(time.time()-T); open(OUT,'a').write(json.dumps(d)+'\n'); print(json.dumps({k:v for k,v in d.items() if k!='prompts'}),flush=True)
print('ALLDONE',flush=True)
