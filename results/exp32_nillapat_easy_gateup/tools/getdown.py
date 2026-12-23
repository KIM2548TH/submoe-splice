# fetch only the BF16 expert down projections from the original safetensors
import json,os,struct,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
D=sys.argv[1]; os.makedirs(D,exist_ok=True); B='https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/'
def rg(f,a,b):
    for k in range(8):
        try:
            r=urllib.request.urlopen(urllib.request.Request(B+f,headers={'Range':f'bytes={a}-{b-1}'}),timeout=60).read(); assert len(r)==b-a; return r
        except Exception as e: err=e; time.sleep(2*k+1)
    raise err
m=json.load(urllib.request.urlopen(B+'model.safetensors.index.json'))['weight_map']; H={}
def one(l):
    n=f'model.language_model.layers.{l}.mlp.experts.down_proj'; o=f'{D}/{l}.bf16'
    if os.path.exists(o): return
    f=m[n]
    if f not in H: k=struct.unpack('<Q',rg(f,0,8))[0]; H[f]=(8+k,json.loads(rg(f,8,8+k)))
    b,h=H[f]; t=h[n]; assert t['dtype']=='BF16' and t['shape']==[256,2048,512],t; a,e=t['data_offsets']
    with open(o+'.p','wb') as w:
        for x in range(b+a,b+e,1<<26): w.write(rg(f,x,min(x+(1<<26),b+e)))
    os.rename(o+'.p',o)
t=time.time()
with ThreadPoolExecutor(6) as ex: list(ex.map(one,range(40)))
print('DOWN done',round(time.time()-t),'s')
