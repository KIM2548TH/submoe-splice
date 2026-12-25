# laptop_k.py : RTX 3050 Ti 4 GB, stock CUDA llama-server (skip patches off), all experts on CPU, 128K context.
# Uses K of 8 experts through --override-kv, so expert bytes read per token are K/8 with no new model file. Output quality is irrelevant here.
import json,os,subprocess,time,urllib.request
R='/home/kimbiaw/local_llm'; M=R+'/.magnitude/models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
C=R+'/llama-cuda/llama-b13385-submoe'; U='http://127.0.0.1:8411'; H=os.path.dirname(os.path.abspath(__file__))
P="Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests."
def gen(n): return json.load(urllib.request.urlopen(urllib.request.Request(U+'/completion',json.dumps(dict(prompt=P,n_predict=n,temperature=0,ignore_eos=True,cache_prompt=False)).encode(),{'Content-Type':'application/json'}),timeout=300))['timings']
smi=lambda: subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,power.draw,memory.used','--format=csv,noheader,nounits'],text=True).strip()
for k in (8,4,6,6,4,8):
    f=open(f'/tmp/exp36_k{k}.log','w'); s=subprocess.Popen([C+'/llama-server','-m',M,'-dev','CUDA0','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-t','6','--port','8411','-np','1','--override-kv',f'qwen4exp.expert_used_count=int:{k}'],stdout=f,stderr=f,env=dict(os.environ,LD_LIBRARY_PATH=C,SUBMOE_SKIP_TAU='0',SUBMOE_WDOWN_COL_Q4='0'))
    try:
        for _ in range(240):
            if s.poll() is not None: raise SystemExit('server died, see '+f.name)
            try: urllib.request.urlopen(U+'/health',timeout=1); break
            except Exception: time.sleep(.5)
        gen(96); g=subprocess.Popen(['sleep','3']); ts=[]
        for i in range(3): ts.append(round(gen(128)['predicted_per_second'],2))
        d=dict(experts_used=k,tok_s=ts,smi_after=smi()); print(json.dumps(d),flush=True); open(H+'/laptop_k.jsonl','a').write(json.dumps(d)+'\n')
    finally: s.terminate(); s.wait(); time.sleep(2)
print('ALLDONE')
