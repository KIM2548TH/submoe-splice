# warm repeat of the MTP timing: one server per n_max, discarded warm-up, 2 runs per prompt, passes in opposite order
import json,sys,urllib.request,subprocess,time
S,M=sys.argv[1],sys.argv[2]
PR={"code":"Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.","thai":"อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
for ps,order in enumerate(([0,1,2,3],[3,2,1,0])):
    for n in order:
        a=[S+'/lib/llama-server','-m',M,'-dev','Vulkan1','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-t','6','--port','8097','-np','1']
        if n: a+=['--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max',str(n)]
        f=open(f'{S}/w_{ps}_{n}.err','w'); q=subprocess.Popen(a,stdout=f,stderr=f)
        for _ in range(120):
            try: urllib.request.urlopen('http://127.0.0.1:8097/health',timeout=1); break
            except Exception: time.sleep(.5)
        def go(p,k):
            r=urllib.request.Request('http://127.0.0.1:8097/v1/chat/completions',json.dumps({"messages":[{"role":"user","content":p}],"temperature":0,"seed":42,"max_tokens":k,"cache_prompt":False}).encode(),{'Content-Type':'application/json'})
            return json.load(urllib.request.urlopen(r,timeout=120))['timings']
        try:
            go(PR['code'],64)
            for rep in range(2):
                for name,p in PR.items():
                    t=go(p,128); st=t['predicted_n']-t.get('draft_n_accepted',0)
                    g=subprocess.run(['nvidia-smi','--query-gpu=power.draw,clocks.sm,clocks_throttle_reasons.active','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
                    print(json.dumps({"pass":ps,"rep":rep,"n_max":n,"text":name,"tok_s":round(t['predicted_per_second'],2),"ms_per_step":round(t['predicted_ms']/st,1),"steps":st,"drafted":t.get('draft_n'),"accepted":t.get('draft_n_accepted'),"gpu_after":g}),flush=True)
        finally: q.terminate(); q.wait(); f.close()
