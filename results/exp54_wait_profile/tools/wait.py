# Exp 54: what is inside "waiting, copying, CPU overhead" of one written step? wait.py MODEL OUT.jsonl N:CACHE:SHARE:TIMERS ...
import sys,json,subprocess,time,urllib.request,os,struct
H=os.path.expanduser('~/submoe_bench/e2e'); HERE=os.path.dirname(os.path.abspath(__file__)); M,OUT=sys.argv[1:3]; U='http://127.0.0.1:8371'; SHM='/dev/shm/schedprof'
PR=dict(code="Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.",thai="อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร")
L=['other scheduler work','prepare graph','record and send commands','wait: router result','wait: before next part','wait: end of step','experts on the CPU','other CPU ops','upload experts (call)','small copies','cache bookkeeping','reading results']
def rd():
    v=struct.unpack('32d32q32d',open(SHM,'rb').read()); return [(v[i],v[32+i],v[64+i]) for i in range(32)]
def chat(p,n): return json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps(dict(messages=[dict(role='user',content=p)],temperature=0,seed=42,max_tokens=n,cache_prompt=False)).encode(),{'Content-Type':'application/json'}),timeout=600))['timings']
for spec in sys.argv[3:]:
    n,cache,share,tm=spec.split(':'); 
    if os.path.exists(SHM): os.remove(SHM)
    a=[H+'/llama-server','-m',M,'-dev','Vulkan0','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','65536','-b','1024','-ub','1024','--reasoning','off','--jinja','-t','16','-np','1','--port','8371','-lm','none']
    if int(cache): a+=['--moe-cache-mib',cache,'--moe-cache-cpu-share',share]
    if int(n): a+=['--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max',n,'--spec-draft-p-min','0.0']
    e=dict(os.environ,LD_LIBRARY_PATH=(HERE+'/lib:' if int(tm) else '')+H,GGML_VK_VISIBLE_DEVICES='0')
    if int(tm): e['SCHEDPROF']=SHM
    f=open(f'{OUT}.{spec.replace(":","_")}.err','w'); s=subprocess.Popen(a,stdout=f,stderr=f,env=e)
    try:
        for _ in range(400):
            if s.poll() is not None: raise RuntimeError('server ended')
            try: urllib.request.urlopen(U+'/health',timeout=1); break
            except OSError: time.sleep(.5)
        for q in PR.values(): chat(q,128)
        for k,q in PR.items():
            z=rd() if int(tm) else None; chat(q,1); x=rd() if int(tm) else None; t=chat(q,192); w=t['predicted_n']; st=w-t.get('draft_n_accepted',0); r=dict(spec=spec,text=k,words=w,steps=st,ms_step=round(t['predicted_ms']/st,2),tok_s=round(t['predicted_per_second'],2))
            if x:
                y=rd()
                for c,cn in enumerate(('model','mtp')):
                    # the prompt pass is the first reply (1 word) and is taken off
                    r[cn]={l:[round((y[16*c+i][0]-x[16*c+i][0]-(x[16*c+i][0]-z[16*c+i][0]))/st,3),round((y[16*c+i][1]-x[16*c+i][1]-(x[16*c+i][1]-z[16*c+i][1]))/st,1),round((y[16*c+i][2]-x[16*c+i][2]-(x[16*c+i][2]-z[16*c+i][2]))/st/2**20,2)] for i,l in enumerate(L)}
                r['outside']=round(r['ms_step']-sum(v[0] for cn in ('model','mtp') for v in r[cn].values()),2)
            print(json.dumps(r),flush=True); open(OUT,'a').write(json.dumps(r)+'\n')
    except Exception as ex: print(spec,'ERR',repr(ex),flush=True)
    s.terminate(); s.wait(); f.close(); time.sleep(1)
