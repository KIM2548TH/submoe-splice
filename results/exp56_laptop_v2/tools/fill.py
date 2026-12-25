# Laptop speed with a really long prompt: reads N tokens of this repo's own docs and code with a code word hidden in the middle, asks for it, then writes 256 words of code and of Thai on top of the filled context.
# fill.py OUT.jsonl MODEL SERVER NAME CTX PROMPT_TOKENS [extra llama-server flags...]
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
    tk = []
    for f in files:
        tk += post('/tokenize', {"content": f'\n\n# File: {f}\n' + git('show', f'{REV}:{f}')})['tokens']
        if len(tk) > N: break
    d['text_tokens_available'] = len(tk); h = N // 2; doc = post('/detokenize', {"tokens": tk[:h]})['content'] + '\n\nNote: the door code of the lab is ORCHID-7492.\n\n' + post('/detokenize', {"tokens": tk[h:N]})['content']
    base = [{"role": "user", "content": doc + '\n\nWhat is the door code of the lab? Answer with the code only.'}]
    def ask(m, n): r = post('/v1/chat/completions', {"messages": m, "temperature": 0, "seed": 42, "max_tokens": n, "cache_prompt": True}); return r['timings'], r['choices'][0]['message']['content']
    b = disk(); t, ans = ask(base, 32); d.update(prompt_n=t['prompt_n'], prefill_tok_s=round(t['prompt_per_second'], 1), prefill_s=round(t['prompt_ms'] / 1000), prefill_ssd_mb=round(disk() - b), needle='ORCHID-7492' in ans, answer=ans[:80])
    m = base + [{"role": "assistant", "content": ans}]
    for k, q in (('code', 'Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.'), ('thai', 'อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร')):
        b = disk(); t, x = ask(m + [{"role": "user", "content": q}], 256); d[k] = round(t['predicted_per_second'], 2); d[k + '_ssd_mb'] = round(disk() - b); d[k + '_new_prompt'] = t['prompt_n']
    d['vram_mib'] = int(smi('memory.used')); d['ram_avail_mib'] = mem('MemAvailable'); d['swap_used_mib'] = mem('SwapTotal') - mem('SwapFree')
except Exception as x: d['err'] = repr(x)[:500]
p.terminate(); p.wait(30); d['wall_s'] = round(time.time() - T)
open(out, 'a').write(json.dumps(d, ensure_ascii=False) + '\n'); print(json.dumps(d, ensure_ascii=False), flush=True)
