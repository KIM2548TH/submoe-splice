# Exp 46f: ceiling of a perfect, free 50% neuron skip at large batch. HALF file = 256 of 512 neurons per expert (Exp 36), text is nonsense, only speed counts.
import sys,json,subprocess,time,urllib.request,os,array
from concurrent.futures import ThreadPoolExecutor
E=os.path.expanduser('~/submoe_bench/e2e'); D=sys.argv[1]; out=sys.argv[2]; P='http://127.0.0.1:8347'
def tok(n): a=array.array('i'); a.frombytes(open(f'{E}/tok/{n}.bin','rb').read()); return list(a)
A=tok('en')+tok('py')+tok('th')
def post(d): return json.load(urllib.request.urlopen(urllib.request.Request(P+'/completion',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=600))
def run(name,f,nc):
    lf=open(f'{os.path.dirname(out)}/ceil_{name}_{nc}.err','w')
    p=subprocess.Popen([E+'/llama-server','-m',f'{D}/{f}','-dev','Vulkan0','-ngl','99','-ncmoe',str(nc),'-fit','off','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','32768','-np','32','-kvu','-t','16','--port','8347'],stdout=lf,stderr=lf,env=dict(os.environ,LD_LIBRARY_PATH=E,GGML_VK_VISIBLE_DEVICES='0'))
    d={"model":name,"experts":"gpu" if nc==0 else "cpu"}
    try:
        for _ in range(300):
            if p.poll() is not None: d['err']=f'exit {p.returncode}'; return d
            try: urllib.request.urlopen(P+'/health',timeout=1); break
            except Exception: time.sleep(.3)
        g=lambda i,n,m:post({"prompt":A[i*600:i*600+n],"n_predict":m,"temperature":0,"ignore_eos":True,"cache_prompt":False})['timings']
        g(90,64,32)
        for B in (1,8,32):
            r=[]
            for _ in range(2):
                with ThreadPoolExecutor(B) as ex: T=list(ex.map(lambda i:g(i,32,96),range(B)))
                r.append(round(sum(t['predicted_per_second'] for t in T),1))
            d[f'decode_total_b{B}']=r
        n=16384 if nc==0 else 6144; d['prefill']=[round(post({"prompt":A[o:o+n],"n_predict":1,"temperature":0,"cache_prompt":False})['timings']['prompt_per_second'],1) for o in (0,n)]
    except Exception as e: d['err']=str(e)[:200]
    finally: p.terminate(); p.wait(); lf.close(); time.sleep(1)
    return d
for nc in (0,40):
    for n,f in (('T2_full','Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf'),('T2_half','HALF-SubMoE-T2-00001-of-00002.gguf'),('T2_full','Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf')):
        s=json.dumps(run(n,f,nc)); print(s,flush=True); open(out,'a').write(s+'\n')
print('ALLDONE',flush=True)
