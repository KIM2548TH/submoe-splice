# Exp 48: does the 4 GB recipe fit and speed up with a larger -ub? RTX 3050 Ti laptop, CUDA b13385. ub_laptop.py OUT.jsonl MODEL SERVER UB:CACHE ...
import sys,json,subprocess,time,urllib.request,os
out,M,B=sys.argv[1:4]; U='http://127.0.0.1:18993'
def post(p,d): return json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=600))
def smi(q): return subprocess.check_output(['nvidia-smi','--query-gpu='+q,'--format=csv,noheader,nounits'],text=True).strip()
TXT=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../README.md')).read()
PR={"code":"Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.","thai":"อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
def chat(p,n): return post('/v1/chat/completions',{"messages":[{"role":"user","content":p}],"temperature":0,"seed":42,"max_tokens":n,"cache_prompt":False})
env=dict(os.environ,LD_LIBRARY_PATH=os.path.dirname(B)); env.pop('SUBMOE_SKIP_TAU',None)
for spec in sys.argv[4:]:
    ub,cache=map(int,spec.split(':')); d=dict(ub=ub,cache_mib=cache); T=time.time()
    a=[B,'-m',M,'-dev','CUDA0','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','126976','-b',str(max(512,ub)),'-ub',str(ub),'-t','6','-np','1','--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max','1','--spec-draft-p-min','0.0','--host','127.0.0.1','--port','18993','--reasoning','off']
    if cache: a+=['--moe-cache-mib',str(cache),'--moe-cache-cpu-share','0.80']
    log=f'/tmp/claude-1000/s/412354849886/scratchpad/exp48/lap_{ub}_{cache}.log'; p=subprocess.Popen(a,env=env,stdout=open(log,'w'),stderr=subprocess.STDOUT)
    try:
        while True:
            try: urllib.request.urlopen(U+'/health',timeout=2); break
            except Exception:
                if p.poll() is not None or time.time()-T>150: raise RuntimeError('no start: '+open(log).read()[-300:])
                time.sleep(1)
        tk=post('/tokenize',{"content":TXT})['tokens']; n=4096
        r=[post('/completion',{"prompt":tk[o:o+n],"n_predict":1,"temperature":0,"cache_prompt":False})['timings'] for o in (0,n)]
        d['prefill_tok_s']=[round(x['prompt_per_second'],1) for x in r]; d['clk_power']=smi('clocks.sm,clocks.mem,enforced.power.limit,temperature.gpu')
        chat(PR['code'],96)
        for k in PR: q=chat(PR[k],160); d[k]=round(q['timings']['predicted_per_second'],2); d[k+'_text']=q['choices'][0]['message']['content']
        d['vram_mib']=int(smi('memory.used'))
    except Exception as x: d['err']=repr(x)[:400]
    p.terminate(); p.wait(20); time.sleep(2); d['wall_s']=round(time.time()-T); open(out,'a').write(json.dumps(d,ensure_ascii=False)+'\n'); print(json.dumps({k:v for k,v in d.items() if not k.endswith('_text')}),flush=True)
print('ALLDONE',flush=True)
