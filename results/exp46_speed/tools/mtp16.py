# Exp 46a: lossless speed on one 16 GB card: MTP n_max and ubatch sweep, stock llama.cpp b13385 Vulkan, 128K context, q4_0 KV
import sys,json,subprocess,time,urllib.request,glob,os,array,hashlib
E=os.path.expanduser('~/submoe_bench/e2e'); D=sys.argv[1]; out=sys.argv[2]; LOG=os.path.dirname(out); P='http://127.0.0.1:8346'
def tok(n): a=array.array('i'); a.frombytes(open(f'{E}/tok/{n}.bin','rb').read()); return list(a)
LONG=(tok('en')+tok('py')+tok('th')+tok('cal'))*2
PR={"code":"Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.","thai":"อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
V=lambda:[int(open(f).read())>>20 for f in sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))]
G=lambda:[int(open(f).read())>>20 for f in sorted(glob.glob('/sys/class/drm/card*/device/mem_info_gtt_used'))]
def post(u,d): return json.load(urllib.request.urlopen(urllib.request.Request(P+u,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=1500))
def run(name,f,ncmoe,n,ub,long_):
    d={"model":name,"mtp":n,"ub":ub,"ncmoe":ncmoe}; v0,g0=V(),G(); lf=open(f'{LOG}/mtp16_{name}_n{n}_ub{ub}.err','w')
    c=[E+'/llama-server','-m',f'{D}/{f}','-dev','Vulkan0','-ngl','99','-ncmoe',str(ncmoe),'-fit','off','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-b',str(max(2048,ub)),'-ub',str(ub),'-t','16','--port','8346','-np','1']
    if n: c+=['--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max',str(n),'--spec-draft-p-min','0.0']
    p=subprocess.Popen(c,stdout=lf,stderr=lf,env=dict(os.environ,LD_LIBRARY_PATH=E,GGML_VK_VISIBLE_DEVICES='0'))
    try:
        for _ in range(500):
            if p.poll() is not None: d['err']=f'server exit {p.returncode}'; return d
            try: urllib.request.urlopen(P+'/health',timeout=1); break
            except Exception: time.sleep(.5)
        def gen(k,m): 
            r=post('/v1/chat/completions',{"messages":[{"role":"user","content":PR[k]}],"temperature":0,"seed":42,"max_tokens":m,"cache_prompt":False}); g=r['choices'][0]['message']; return r['timings'],(g.get('reasoning_content') or '')+'|'+(g.get('content') or '')
        gen('code',64)
        for k in PR:
            r=[gen(k,256) for _ in range(3)]; d[k]=[round(t['predicted_per_second'],2) for t,_ in r]; d[k+'_sha']=hashlib.sha1(r[-1][1].encode()).hexdigest()[:10]; open(f'{LOG}/txt_{name}_n{n}_ub{ub}_{k}.txt','w').write(r[-1][1])
            t=r[-1][0]
            if t.get('draft_n'): d[k+'_acc']=round(100*t['draft_n_accepted']/t['draft_n'],1)
        if long_:
            x=post('/completion',{"prompt":LONG,"n_predict":128,"temperature":0,"ignore_eos":True,"cache_prompt":False})['timings']; d.update(long_n=x['prompt_n'],prefill=round(x['prompt_per_second'],1),prefill_s=round(x['prompt_ms']/1000,1),long_decode=round(x['predicted_per_second'],2))
        d['vram_mib']=max(b-a for a,b in zip(v0,V())); d['gtt_mib']=max(b-a for a,b in zip(g0,G()))
    except Exception as e: d['err']=str(e)[:200]
    finally: p.terminate(); p.wait(); lf.close(); time.sleep(2)
    return d
B='Qwen4-35B-A3B-'; v2=('T2_Fast_v2',B+'SubMoE-T2-Fast-v2-00001-of-00002.gguf',0); q3=('Q3_K_XXS',B+'GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf',0); q4=('Q4_K_S',B+'GSQ-RCO-Q4_K_S-00001-of-00002.gguf',10); t2=('SubMoE_T2',B+'SubMoE-T2-00001-of-00002.gguf',0)
J=[(v2,0,512,1),(v2,1,512,1),(v2,2,512,1),(v2,3,512,1),(v2,0,1024,1),(v2,0,2048,1),(v2,0,4096,1),(q3,0,512,0),(q3,1,512,0),(q3,2,512,0),(q3,3,512,0),(q4,0,512,0),(q4,1,512,0),(q4,2,512,0),(t2,2,512,0)]
for (n,f,nc),m,ub,l in J:
    r=run(n,f,nc,m,ub,l); s=json.dumps(r); print(s,flush=True); open(out,'a').write(s+'\n')
print('ALLDONE',flush=True)
