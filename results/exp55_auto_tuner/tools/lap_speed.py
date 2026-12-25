# Laptop speed with one submoe-serve setting: prefill of 4,096 tokens (2 different texts), then writing, plus MB read from the SSD in each part.
# lap_speed.py OUT.jsonl MODEL SERVER NAME [extra llama-server flags...]
import sys, json, subprocess, threading, time, urllib.request, os
out, M, B, name = sys.argv[1:5]; extra = sys.argv[5:]; U = 'http://127.0.0.1:18994'
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=300))
def smi(q): return subprocess.check_output(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader,nounits'], text=True).strip()
def disk(): return sum(int(l.split()[5]) for l in open('/proc/diskstats') if l.split()[2] == 'nvme0n1') * 512 / 1e6
def avail(): return int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
def swap_free(): return int([l for l in open('/proc/meminfo') if l.startswith('SwapFree')][0].split()[1]) // 1024
def guard():  # Stop before the model pushes the user's other programs out of RAM.
    s0 = swap_free()
    while p.poll() is None:
        if s0 - swap_free() > 3000 or swap_free() < 800: d['stopped'] = f'swap grew from {8191 - s0} to {8191 - swap_free()} MiB'; p.terminate(); return
        time.sleep(1)
PR = {"code": "Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.", "thai": "อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร"}
def chat(p, n): return post('/v1/chat/completions', {"messages": [{"role": "user", "content": p}], "temperature": 0, "seed": 42, "max_tokens": n, "cache_prompt": False})
TXT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../README.md')).read()
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(B)); env.pop('SUBMOE_SKIP_TAU', None)
d = dict(name=name, flags=' '.join(extra), ram_avail_before_mib=avail()); T = time.time()
a = [B, '-m', M, '-dev', os.environ.get('LAP_DEV', 'CUDA0'), '-ngl', '99', '-lzm', 'auto', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-t', '6', '-np', '1', '--host', '127.0.0.1', '--port', '18994', '--reasoning', 'off'] + extra
log = f'{os.path.dirname(os.path.abspath(out))}/srv_{name}.log'; p = subprocess.Popen(a, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
threading.Thread(target=guard, daemon=True).start()
try:
    while True:
        try: urllib.request.urlopen(U + '/health', timeout=2); break
        except Exception:
            if p.poll() is not None or time.time() - T > 120: raise RuntimeError('no start: ' + open(log).read()[-400:])
            time.sleep(1)
    d['load_s'] = round(time.time() - T); chat(PR['code'], 64)
    tk = post('/tokenize', {"content": TXT})['tokens']; n = 4096
    for i in (0, 1):
        b = disk(); r = post('/completion', {"prompt": tk[i * n:(i + 1) * n], "n_predict": 1, "temperature": 0, "cache_prompt": False})['timings']
        d[f'prefill{i+1}'] = round(r['prompt_per_second'], 1); d[f'prefill{i+1}_ssd_mb'] = round(disk() - b)
    d['clk_mem_power_temp'] = smi('clocks.sm,clocks.mem,enforced.power.limit,temperature.gpu'); chat(PR['thai'], 64)
    for k in PR:
        b = disk(); q = chat(PR[k], 192)['timings']; d[k] = round(q['predicted_per_second'], 2); d[k + '_ssd_mb'] = round(disk() - b)
    d['vram_mib'] = int(smi('memory.used')); d['ram_avail_mib'] = avail()
except Exception as x: d['err'] = repr(x)[:500]
p.terminate(); p.wait(30); d['wall_s'] = round(time.time() - T)
open(out, 'a').write(json.dumps(d, ensure_ascii=False) + '\n'); print(json.dumps(d, ensure_ascii=False), flush=True)
