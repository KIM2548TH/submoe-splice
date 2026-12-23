import json,sys,urllib.request,subprocess,time,re,os
S,M=sys.argv[1],sys.argv[2]
PR={"code":"Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.","thai":"อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
for n in map(int,sys.argv[3].split(',')):
    for name,p in PR.items():
        a=[S+'/lib/llama-server','-m',M,'-dev','Vulkan1','-ngl','99','-cmoe','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-t','6','--port','8097','-np','1','-lv','4']
        if n: a+=['--spec-type','draft-mtp','-ctkd','q4_0','-ctvd','q4_0','--spec-draft-n-max',str(n)]
        f=open(f'{S}/s_{n}_{name}.err','w'); q=subprocess.Popen(a,stdout=f,stderr=f)
        for _ in range(120):
            try: urllib.request.urlopen('http://127.0.0.1:8097/health',timeout=1); break
            except Exception: time.sleep(.5)
        def go(k):
            r=urllib.request.Request('http://127.0.0.1:8097/v1/chat/completions',json.dumps({"messages":[{"role":"user","content":p}],"temperature":0,"seed":42,"max_tokens":k}).encode(),{'Content-Type':'application/json'})
            return json.load(urllib.request.urlopen(r,timeout=120))
        t=go(128)['timings']; q.terminate(); q.wait(); f.close()
        e=open(f.name).read(); T={m[0]:(int(m[1])/1000,int(m[2])) for m in re.findall(r'TIMER (\w+) us=(\d+) n=(\d+)',e)}
        g=t['predicted_n']; ms=t['predicted_ms']; steps=g-t.get('draft_n_accepted',0)
        print(json.dumps({"n_max":n,"text":name,"tok_s":round(t['predicted_per_second'],2),"ms_per_step":round(ms/steps,1),"steps":steps,"drafted":t.get('draft_n'),"accepted":t.get('draft_n_accepted'),
          "cpu_main_moe_ms_total":round(sum(T[k][0] for k in('gate','up','down'))),"main_moe_layer_calls":T['gate'][1],"cpu_mtp_moe_ms_total":round(T['mtp_moe'][0]),"mtp_calls":T['mtp_moe'][1],"other_cpu_ms":round(T['other_cpu'][0]),"decode_ms":round(ms),"prompt_ms":round(t['prompt_ms'])}),flush=True)
