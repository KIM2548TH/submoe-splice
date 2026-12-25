#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 00:20:00
#SBATCH -o /home/%u/submoe_bench/ceiling/out_cross.log
# Same placement (T2, 38 layers of experts on CPU): full file with K=8, 6, 4 experts vs the half-neuron file with K=8, through llama-server
L=/var/tmp/submoe_$USER; cd ~/submoe_bench/ceiling; export LD_LIBRARY_PATH=$PWD:$HOME/submoe_bench/e2e GGML_VK_VISIBLE_DEVICES=0
python3 - $L <<'PY'
import json,subprocess,sys,time,urllib.request
L=sys.argv[1]; U='http://127.0.0.1:8412'; P="Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests."
def gen(n): return json.load(urllib.request.urlopen(urllib.request.Request(U+'/completion',json.dumps(dict(prompt=P,n_predict=n,temperature=0,ignore_eos=True,cache_prompt=False)).encode(),{'Content-Type':'application/json'}),timeout=300))['timings']
for pre,k in (('Qwen4-35B-A3B',8),('HALF',8),('Qwen4-35B-A3B',4),('Qwen4-35B-A3B',6),('Qwen4-35B-A3B',8)):
    f=open('cross.err','a'); s=subprocess.Popen(['../e2e/llama-server','-m',f'{L}/{pre}-SubMoE-T2-00001-of-00002.gguf','-dev','Vulkan0','-ngl','99','-ncmoe','38','-fit','off','-lzm','auto','-fa','on','-ctk','q4_0','-ctv','q4_0','-c','131072','-t','16','--port','8412','-np','1','--override-kv',f'qwen4exp.expert_used_count=int:{k}'],stdout=f,stderr=f)
    for _ in range(400):
        if s.poll() is not None: raise SystemExit('died')
        try: urllib.request.urlopen(U+'/health',timeout=1); break
        except Exception: time.sleep(.5)
    gen(96); print(json.dumps(dict(file=pre,experts_used=k,tok_s=[round(gen(256)['predicted_per_second'],2) for _ in range(3)])),flush=True); s.terminate(); s.wait(); time.sleep(1)
PY
echo ALLDONE
