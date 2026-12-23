# e2e.py MODELDIR OUT.jsonl TIERS_MIB LONG(0/1) NAME=SHARD1... : llama-server end to end at a VRAM cap, stock llama.cpp b13385 Vulkan
# As many expert layers as fit go to the GPU (-ncmoe), rest on the CPU; 128K context, q4_0 KV, flash attention.
import sys,json,subprocess,time,urllib.request,glob,os,array,signal
D,out,tiers,long_=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')],int(sys.argv[4]); H=os.path.dirname(os.path.abspath(__file__)); P='http://127.0.0.1:8311'
exec(open(H+'/../splice.py').read().split('out,bp,gp,dd=')[0])
def tok(n): a=array.array('i'); a.frombytes(open(f'{H}/tok/{n}.bin','rb').read()); return list(a)
LONG=(tok('en')+tok('py')+tok('th')+tok('cal'))*2
PR={"code":"Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.","thai":"อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
V=lambda: [int(open(f).read())>>20 for f in sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))]
def post(u,d): return json.load(urllib.request.urlopen(urllib.request.Request(P+u,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=1500))
class S:
    def __init__(s,m,nc,t,tag):
        s.v0=V(); s.f=open(f'{H}/log_{tag}.err','w')
        s.p=subprocess.Popen([H+'/llama-server','-m',m,'-dev','Vulkan0','-ngl','99','-ncmoe',str(nc),'-fit','off','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-t',str(t),'--port','8311','-np','1'],stdout=s.f,stderr=s.f,env=dict(os.environ,LD_LIBRARY_PATH=H,GGML_VK_VISIBLE_DEVICES='0'))
        for _ in range(400):
            if s.p.poll() is not None: raise SystemExit('server died: '+tag)
            try: urllib.request.urlopen(P+'/health',timeout=1); break
            except Exception: time.sleep(.5)
        s.gen('code',64)
    def vram(s): return max(b-a for a,b in zip(s.v0,V()))
    def gen(s,k,n): return post('/v1/chat/completions',{"messages":[{"role":"user","content":PR[k]}],"temperature":0,"seed":42,"max_tokens":n,"cache_prompt":False})['timings']
    def close(s): s.p.terminate(); s.p.wait(); s.f.close(); time.sleep(2)
def log(d): print(json.dumps(d),flush=True); open(out,'a').write(json.dumps(d)+'\n')
M={}
for a in sys.argv[5:]:
    n,f=a.split('='); h=hdr(f'{D}/{f}'); L=[sum(h['T'][f'blk.{l}.ffn_{p}_exps.weight'][3] for p in('gate','up','down'))>>20 for l in range(40)]; best=(0,)
    for t in (8,16):
        s=S(f'{D}/{f}',40,t,f'{n}_base_t{t}'); r=sorted(s.gen('code',128)['predicted_per_second'] for _ in range(3))[1]; v=s.vram(); s.close(); log({"model":n,"probe":"all experts on CPU","threads":t,"vram_mib":v,"tok_s":round(r,2)})
        if r>best[0]: best=(r,t,v)
    M[n]=(f,L,best[1],best[2])
for cap in tiers:
    for n,(f,L,t,base) in M.items():
        b=cap-200; nc=40; u=base
        while nc and u+L[nc-1]<=b: nc-=1; u+=L[nc]
        while True:
            s=S(f'{D}/{f}',nc,t,f'{n}_{cap}')
            if s.vram()<=b or nc>=40: break
            s.close(); nc+=1
        r={k:[round(s.gen(k,256)['predicted_per_second'],2) for _ in range(3)] for k in PR}; d={"model":n,"tier_mib":cap,"expert_layers_on_gpu":40-nc,"threads":t,"code_tok_s":r['code'],"thai_tok_s":r['thai']}
        if long_:
            x=post('/completion',{"prompt":LONG,"n_predict":128,"temperature":0,"ignore_eos":True,"cache_prompt":False})['timings']; d.update(long_prompt_tokens=x['prompt_n'],prefill_tok_s=round(x['prompt_per_second'],1),prefill_s=round(x['prompt_ms']/1000,1),long_decode_tok_s=round(x['predicted_per_second'],2))
        d['vram_mib']=s.vram(); log(d); s.close()
print('ALLDONE',flush=True)
