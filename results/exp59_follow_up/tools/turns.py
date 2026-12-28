# What a follow-up question costs: a long document A (three questions), another document B, B with one line added in the middle, a short document C, and B again.
# turns.py OUT.jsonl MODEL SERVER NAME CTX PROMPT_TOKENS [extra llama-server flags...]
import sys, json, subprocess, threading, time, urllib.request, os
out, M, B, name = sys.argv[1:5]; ctx, N = int(sys.argv[5]), int(sys.argv[6]); extra = sys.argv[7:]; U = 'http://127.0.0.1:18995'; REV = '0aa6033'
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')
def git(*a): return subprocess.check_output(['git', '-C', R, *a], text=True, errors='replace')
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=2400))
def smi(q): return subprocess.check_output(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader,nounits'], text=True).strip()
def disk(): return sum(int(l.split()[5]) for l in open('/proc/diskstats') if l.split()[2] == 'nvme0n1') * 512 / 1e6
def mem(k): return int([l for l in open('/proc/meminfo') if l.startswith(k + ':')][0].split()[1]) // 1024
files = [f for f in git('ls-tree', '-r', '--name-only', REV).split('\n') if f.endswith(('.md', '.py')) and int(git('cat-file', '-s', f'{REV}:{f}')) < 60000]
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(B)); env.pop('SUBMOE_SKIP_TAU', None)
d = dict(name=name, ctx=ctx, flags=' '.join(extra), ram_avail_before_mib=mem('MemAvailable')); T = time.time()
a = [B, '-m', M, '-dev', 'CUDA0', '-ngl', '99', '-lzm', 'auto', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-t', '6', '-np', '1', '--host', '127.0.0.1', '--port', '18995', '--reasoning', 'off', '-cmoe', '-c', str(ctx)] + extra
log = f'{os.path.dirname(os.path.abspath(out))}/logs/srv_{name}.log'; p = subprocess.Popen(a, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT); d['clk'] = []
def guard():  # Stop before the model pushes the user's other programs out of RAM; note the clocks every 30 s.
    s0 = mem('SwapFree'); i = 0
    while p.poll() is None:
        if s0 - mem('SwapFree') > 3000 or mem('SwapFree') < 800: d['stopped'] = 'swap grew too much'; p.terminate(); return
        i += 1
        if i % 30 == 0: d['clk'].append(smi('clocks.sm,clocks.mem,power.draw,temperature.gpu'))
        time.sleep(1)
threading.Thread(target=guard, daemon=True).start()
try:
    while True:
        try: urllib.request.urlopen(U + '/health', timeout=2); break
        except Exception:
            if p.poll() is not None or time.time() - T > 120: raise RuntimeError('no start: ' + open(log).read()[-400:])
            time.sleep(1)
    tok = lambda s: post('/tokenize', {"content": s})['tokens']; text = lambda t: post('/detokenize', {"tokens": t})['content']
    tk = []
    for x in files:
        tk += tok(f'\n\n# File: {x}\n' + git('show', f'{REV}:{x}'))
        if len(tk) > N + 5000: break
    A, C = 'Document A\n' + text(tk[:N]), 'Document C\n' + text(tk[N:N + 4000]); bt = tok(git('show', f'{REV}:README.md'))[:30000]; assert len(bt) == 30000 and len(tk) > N + 4000
    B1, B2 = 'Document B\n' + text(bt[:15000]), text(bt[15000:]); B, Bx = B1 + B2, B1 + '\nThis line was added in the middle.\n' + B2
    def ask(step, m):  # streams, so the time to the first word is what a person waits
        t0 = time.time(); first = None; txt = ''; tm = None
        q = urllib.request.Request(U + '/v1/chat/completions', json.dumps({"messages": m, "temperature": 0, "seed": 42, "max_tokens": 48, "cache_prompt": True, "stream": True}).encode(), {'Content-Type': 'application/json'})
        for l in urllib.request.urlopen(q, timeout=2400):
            if not l.startswith(b'data: {'): continue
            e = json.loads(l[6:]); tm = e.get('timings') or tm
            w = (e['choices'][0]['delta'].get('content') or '') if e.get('choices') else ''
            if w and first is None: first = time.time() - t0
            txt += w
        d['steps'].append(dict(step=step, cache_n=tm['cache_n'], prompt_n=tm['prompt_n'], prompt_s=round(tm['prompt_ms'] / 1000, 2), first_word_s=round(first, 2), write_tok_s=round(tm['predicted_per_second'], 1), answer=txt[:60])); print(d['steps'][-1], flush=True); return m + [{"role": "assistant", "content": txt}]
    u = lambda c: [{"role": "user", "content": c}]; Q = '\n\nWhat is this document about? Answer in one sentence.'; d['steps'] = []
    m = ask('A first question', u(A + Q)); m = ask('A second question', m + u('Which file is shown first in it? Name only.')); ask('A third question', m + u('Give one number from the document and say what it means.'))
    m = ask('B first question', u(B + Q)); ask('B second question', m + u('Name one GPU mentioned in it.'))
    ask('B with a line added in the middle', u(Bx + Q)); ask('C first question', u(C + Q)); ask('B again after C', u(Bx + Q))
    d['vram_mib'] = int(smi('memory.used')); d['ram_avail_mib'] = mem('MemAvailable'); d['swap_used_mib'] = mem('SwapTotal') - mem('SwapFree')
except Exception as x: d['err'] = repr(x)[:500]
p.terminate(); p.wait(30); d['wall_s'] = round(time.time() - T)
open(out, 'a').write(json.dumps(d, ensure_ascii=False) + '\n'); print(json.dumps(d, ensure_ascii=False), flush=True)
