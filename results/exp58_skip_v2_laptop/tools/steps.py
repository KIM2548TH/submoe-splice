# Exp 58: llama.cpp defaults, the submoe-serve settings, and the up-only gate skip (SUBMOE_SKIP_TAU) on the 4 GB laptop.
# steps.py OUT.jsonl MODEL SERVER NAME TAU [every llama-server flag...]   TAU 0 = no skip. One server start per call: warm-up, reading two 4,096-token texts, then four prompts twice, 160 tokens each.
import sys, json, subprocess, threading, time, urllib.request, os
out, M, B, name, tau = sys.argv[1:6]; extra = sys.argv[6:]; U = 'http://127.0.0.1:18993'
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=300))
def disk(): return sum(int(l.split()[5]) for l in open('/proc/diskstats') if l.split()[2] == 'nvme0n1') * 512 / 1e6
def mem(k): return int([l for l in open('/proc/meminfo') if l.startswith(k + ':')][0].split()[1]) // 1024
P = {'code': 'Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.', 'thai': 'อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร',
     'sql': 'Design a PostgreSQL schema for a library with books, members and loans, then write five useful queries.', 'en': 'Explain how a refrigerator works to a curious teenager, step by step.'}
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(B), SUBMOE_SKIP_STATS='1'); env.pop('SUBMOE_SKIP_TAU', None)
if float(tau): env['SUBMOE_SKIP_TAU'] = tau
log = os.environ.get('LOG', '/dev/null'); d = dict(name=name, tau=tau, flags=' '.join(extra), ram_avail_before_mib=mem('MemAvailable')); T = time.time()
p = subprocess.Popen([B, '-m', M, '-dev', 'CUDA0', '--host', '127.0.0.1', '--port', '18993', '--reasoning', 'off'] + extra, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
TXT = subprocess.check_output(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'show', '0aa6033:README.md'], text=True)
def guard():
    s0 = mem('SwapFree')
    while p.poll() is None:
        if s0 - mem('SwapFree') > 3000 or mem('SwapFree') < 800: d['stopped'] = 'swap grew too much'; p.terminate(); return
        time.sleep(1)
threading.Thread(target=guard, daemon=True).start()
def chat(q, n): return post('/v1/chat/completions', {"messages": [{"role": "user", "content": q}], "temperature": 0, "seed": 42, "max_tokens": n, "cache_prompt": False})['timings']
try:
    while True:
        try: urllib.request.urlopen(U + '/health', timeout=2); break
        except Exception:
            if p.poll() is not None or time.time() - T > 90: raise RuntimeError('no start')
            time.sleep(1)
    for k in P: chat(P[k], 96)
    tk = post('/tokenize', {"content": TXT})['tokens']; d['read'] = [round(post('/completion', {"prompt": tk[i * 4096:(i + 1) * 4096], "n_predict": 1, "temperature": 0, "cache_prompt": False})['timings']['prompt_per_second'], 1) for i in (0, 1)]
    b = disk(); d['runs'] = {k: [] for k in P}
    for _ in range(2):
        for k in P: t = chat(P[k], 160); d['runs'][k].append(dict(n=t['predicted_n'], ms=round(t['predicted_ms'], 1), acc=t.get('draft_n_accepted', 0)))
    a = [r for v in d['runs'].values() for r in v]; n, ms, acc = (sum(r[x] for r in a) for x in ('n', 'ms', 'acc'))
    d.update(tok_s=round(1e3 * n / ms, 2), ms_per_step=round(ms / (n - acc), 2), words_per_step=round(n / (n - acc), 3), vram_mib=int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)), ssd_mb=round(disk() - b), swap_used_mib=mem('SwapTotal') - mem('SwapFree'))
except Exception as x: d['err'] = repr(x)[:300]
p.terminate(); p.wait(30); d['wall_s'] = round(time.time() - T); open(out, 'a').write(json.dumps(d, ensure_ascii=False) + '\n'); print(json.dumps({k: v for k, v in d.items() if k != 'runs'}, ensure_ascii=False), flush=True)
