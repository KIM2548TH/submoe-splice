# Exp 48: -ub / -lm / expert-cache sweep on COE-AI-41 (GTX 1660 SUPER 6 GB, i7-11700, 32 GB Windows), llama.cpp b13683 CUDA, SubMoE-T2 + IQ4_NL shard 2.
# Runs in WSL2; the server is the native Windows exe. ub1660.py OUT.jsonl NAME:ctx:ub:cache:lm[:MODEL[:CPUSHARE[:THREADS]]] ...  (MODEL is T2, the default, or T2-Fast-v2; names starting with d_ skip the prefill test; m_ runs 8 prompts of 256 words and counts the MTP steps)
import sys,json,subprocess,time,urllib.request,os
W='/mnt/c/Windows/System32/'; D='C:\\Users\\student.COE.000\\submoe_bench'; U='http://127.0.0.1:18080'; out=sys.argv[1]
def sh(*a): return subprocess.run(a,stdin=subprocess.DEVNULL,capture_output=True,text=True,errors='replace').stdout
def post(p,d,t=1500): return json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=t))
def vram(): return int(sh(W+'nvidia-smi.exe','--query-gpu=memory.used','--format=csv,noheader,nounits').split()[0])
def ram(): return round(int(sh(W+'WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command','(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory').strip() or 0)/1048576,1)
def stop():
    sh(W+'taskkill.exe','/F','/IM','llama-server.exe'); time.sleep(3)
def start(ctx,ub,cache,lm,model='T2',share='0.90',th='8'):
    a=f'-m {D}\\models\\Qwen4-35B-A3B-SubMoE-{model}-00001-of-00002.gguf --host 127.0.0.1 --port 8080 --alias qwen4-35b-a3b --jinja -ngl 99 -lzm auto -fa on -ctk q4_0 -ctv q4_0 -c {ctx} -b {max(ub,512)} -ub {ub} --reasoning off -t {th} -np 1 -cmoe -lm {lm} --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0'
    if cache: a+=f' --moe-cache-mib {cache} --moe-cache-cpu-share {share}'
    a+=' '+os.environ.get('EXTRA','')  # e.g. EXTRA='-lv 4' to log whether the lookup is within the graph
    subprocess.Popen(['timeout','60',W+'WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',f"Start-Process -FilePath '{D}\\bin\\llama-server.exe' -ArgumentList '{a}' -WindowStyle Hidden -RedirectStandardOutput '{D}\\exp48.log' -RedirectStandardError '{D}\\exp48.err.log'"],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    t=time.time()
    while time.time()-t<240:
        try: urllib.request.urlopen(U+'/health',timeout=2); return round(time.time()-t)
        except Exception: time.sleep(1)
        if time.time()-t>15 and 'llama-server.exe' not in sh(W+'tasklist.exe','/FI','IMAGENAME eq llama-server.exe'): break
    e=open('/mnt/c/Users/student.COE.000/submoe_bench/exp48.err.log',errors='replace').read(); raise RuntimeError('server did not start: '+e[-300:])
def chat(p,n): return post('/v1/chat/completions',{"messages":[{"role":"user","content":p}],"temperature":0,"seed":42,"max_tokens":n,"cache_prompt":False})
PR={"code":"Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.","thai":"อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
MORE=dict(PR,js="Write a JavaScript debounce and throttle library with comments and examples.",sql="Design a PostgreSQL schema for a library with books, members and loans, then write five useful queries.",en="Explain how a refrigerator works to a curious teenager, step by step.",thai2="เขียนเรื่องสั้นภาษาไทยเกี่ยวกับเด็กชายที่หลงทางในตลาดน้ำ",thai3="สรุปข้อดีข้อเสียของการติดโซลาร์เซลล์บนหลังคาบ้านในประเทศไทย",en2="Compare the causes of the First and the Second World War in a short essay.")
hay=json.load(open('/mnt/c/Users/student.COE.000/submoe_bench/req_42b.json')); TXT=max((m['content'] for m in hay['messages']),key=len) if 'messages' in hay else hay['prompt']
for spec in sys.argv[2:]:
    name,ctx,ub,cache,lm,*mo=spec.split(':'); mo=mo+['T2','0.90','8'][len(mo):]; ctx,ub,cache=int(ctx),int(ub),int(cache); d=dict(name=name,model=mo[0],ctx=ctx,ub=ub,cache_mib=cache,lm=lm,share=mo[1],threads=mo[2]); T=time.time()
    try:
        stop(); d['vram_idle']=vram(); d['load_s']=start(ctx,ub,cache,lm,*mo); tk=post('/tokenize',{"content":TXT})['tokens']
        if name.startswith('fill'):  # the whole 120K-token request of Exp 42b, then a follow-up on the filled context
            q=dict(hay,messages=hay['messages'][:1],temperature=0,seed=42,max_tokens=128,cache_prompt=True,stream=False); x=post('/v1/chat/completions',q); t=x['timings']; ans=x['choices'][0]['message']['content']
            d.update(prompt_n=t['prompt_n'],prefill_tok_s=round(t['prompt_per_second'],1),prefill_s=round(t['prompt_ms']/1000),needle='THAI-ORCHID-7492' in ans,answer=ans[:200])
            y=post('/v1/chat/completions',dict(q,max_tokens=256,messages=q['messages']+[{'role':'assistant','content':ans},hay['messages'][2]]))['timings']
            d.update(decode_filled=round(y['predicted_per_second'],2),turn2_new_tokens=y['prompt_n'],vram_mib=vram(),ram_free_gib=ram()); raise StopIteration
        r=[] if name.startswith('d_') else [post('/completion',{"prompt":tk[o:o+8192],"n_predict":1,"temperature":0,"cache_prompt":False})['timings'] for o in (0,8192)]
        d['prefill_tok_s']=[round(x['prompt_per_second'],1) for x in r]; d['prompt_n']=[x['prompt_n'] for x in r]
        chat(PR['code'],256); chat(PR['thai'],128)
        if name.startswith('m_'):
            d['many']={k:(lambda t:dict(n=t['predicted_n'],ms=round(t['predicted_ms']),drafted=t.get('draft_n',0),accepted=t.get('draft_n_accepted',0)))(chat(p,256)['timings']) for k,p in MORE.items()}
            n,ms,acc=(sum(v[x] for v in d['many'].values()) for x in ('n','ms','accepted')); d.update(tok_s=round(1e3*n/ms,2),ms_per_step=round(ms/(n-acc),2),words_per_step=round(n/(n-acc),3))
        else:
          for k in PR:
            q=[chat(PR[k],200) for _ in range(2)]; d[k]=[round(x['timings']['predicted_per_second'],2) for x in q]; d[k+'_text']=q[-1]['choices'][0]['message']['content']
        d['vram_mib']=vram(); d['ram_free_gib']=ram()
        L=open('/mnt/c/Users/student.COE.000/submoe_bench/exp48.err.log',errors='replace').read(); d['log']=[l.strip()[-230:] for l in L.splitlines() if 'within the graph' in l or 'hit rate' in l or ('oe_cache' in l and 'hit' in l)][-4:]
    except StopIteration: pass
    except Exception as x: d['err']=repr(x)[:400]
    d['wall_s']=round(time.time()-T); open(out,'a').write(json.dumps(d,ensure_ascii=False)+'\n'); print(json.dumps({k:v for k,v in d.items() if not k.endswith('_text')},ensure_ascii=False),flush=True)
print('ALLDONE',flush=True)
