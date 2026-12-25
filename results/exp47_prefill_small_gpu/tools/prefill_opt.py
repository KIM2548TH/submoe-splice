# Exp 47: where does small-card prefill time go? all experts in RAM (-ncmoe 40), 128K q4_0 KV, real text, stock llama.cpp b13385 Vulkan.
# prefill_ub.py MODEL OUT.jsonl THREADS UB... ; each prompt is sent twice, only the 2nd counts (the 1st warms the page cache).
import sys,json,subprocess,time,urllib.request,os,array,re,collections
H=os.path.expanduser('~/submoe_bench/e2e'); P='http://127.0.0.1:8351'; m,out,t=sys.argv[1:4]; O=os.path.dirname(os.path.abspath(out))
def tok(n): a=array.array('i'); a.frombytes(open(f'{H}/tok/{n}.bin','rb').read()); return list(a)
A=(tok('en')+tok('py')+tok('th'))[:8192]
def post(d): return json.load(urllib.request.urlopen(urllib.request.Request(P+'/completion',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=600))
def gpu(): return max(int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).split())
for spec in sys.argv[4:]:
    spec,*ex=spec.split('+'); ub,perf=(int(spec[1:]),1) if spec[0]=='p' else (int(spec),0); ex=[y for x in ex for y in x.split('=')]; tag=f'ub{ub}'+('_perf' if perf else '')+'_'.join(['']+[x.strip('-') for x in ex]); f=open(f'{O}/server_{tag}.err','w'); v0=gpu()
    e=dict(os.environ,LD_LIBRARY_PATH=H,GGML_VK_VISIBLE_DEVICES='0'); 
    if perf: e['GGML_VK_PERF_LOGGER']='1'
    p=subprocess.Popen([H+'/llama-server','-m',m,'-dev','Vulkan0','-ngl','99','-ncmoe','40','-fit','off','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-b',str(max(ub,512)),'-ub',str(ub),'-t',t,'--port','8351','-np','1',*ex],stdout=f,stderr=f,env=e); d={'ubatch':ub,'perf_logger':perf,'extra':' '.join(ex)}
    try:
        for _ in range(300):
            if p.poll() is not None: raise RuntimeError('server died')
            try: urllib.request.urlopen(P+'/health',timeout=1); break
            except (OSError,ValueError): time.sleep(.5)
        n=len(A) if ub>256 else 4096
        for i in range(2):
            pos=f.tell(); r=post({"prompt":A[:n],"n_predict":64 if i else 1,"temperature":0,"ignore_eos":True,"cache_prompt":False})['timings']
        d.update(prompt_n=r['prompt_n'],prefill_tok_s=round(r['prompt_per_second'],1),decode_tok_s=round(r['predicted_per_second'],2),vram_mib=gpu()-v0)
    except Exception as x: d['err']=repr(x)[:200]
    p.terminate(); p.wait(); f.close(); print(json.dumps(d),flush=True); open(out,'a').write(json.dumps(d)+'\n'); time.sleep(1)
print('ALLDONE',flush=True)
