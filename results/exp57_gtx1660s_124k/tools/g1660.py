# Exp 57: T2-Fast-v2 at 124K on a GTX 1660 SUPER PC (Windows server started from WSL2).
# g1660.py OUT.jsonl NAME:ctx:ub:cache_mib:load_mode:cpu_share[:MODEL[:"extra flags"]] ...   MODEL is T2-Fast-v2 (default) or T2.
# Names starting with fill read the long text of Exp 56 (text.json: 120,000 tokens, or 60,000 at 64K), the others two pieces of 8,192 tokens. Stops only the server it started.
import sys, json, subprocess, time, urllib.request, os, threading
W = '/mnt/c/Windows/System32/'; D = os.environ['BENCH_DIR_WIN']; DL = os.environ['BENCH_DIR_WSL']; U = 'http://127.0.0.1:18080'; out = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
def ps(c): return subprocess.run([W + 'WindowsPowerShell/v1.0/powershell.exe', '-NoProfile', '-Command', c], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors='replace').stdout.strip()
def post(p, d, t=2400): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=t))
def smi(q): return subprocess.run([W + 'nvidia-smi.exe', '--query-gpu=' + q, '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL, capture_output=True, text=True).stdout.strip()
def ram(): return round(int(ps('(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory') or 0) / 1048576, 1)
def log(): return open(DL + '/exp57.err.log', errors='replace').read()
class Sample:  # card load, clock, power and temperature while a request runs
    def __enter__(s): s.on = True; s.v = []; s.t = threading.Thread(target=s.run); s.t.start(); return s
    def run(s):
        while s.on: s.v.append([float(x) for x in smi('utilization.gpu,clocks.sm,power.draw,temperature.gpu').split(',')]); time.sleep(1)
    def __exit__(s, *a): s.on = False; s.t.join()
    def mean(s): v = s.v[1:] or s.v; return [round(sum(x) / len(v)) for x in zip(*v)]
P = {'code': 'Write a complete Python module with a binary search tree class: insert, delete, search, in-order traversal and tests.', 'thai': 'อธิบายเป็นภาษาไทยอย่างละเอียดว่าทำไมน้ำทะเลถึงเค็ม และความเค็มแต่ละที่ต่างกันเพราะอะไร'}
def ask(m, n, keep): r = post('/v1/chat/completions', {"messages": m, "temperature": 0, "seed": 42, "max_tokens": n, "cache_prompt": keep}); return r['timings'], r['choices'][0]['message']['content']
TEXT = json.load(open(HERE + '/text.json'))
for spec in sys.argv[2:]:
    name, ctx, ub, cache, lm, share, *mo = spec.split(':'); model = mo[0] if mo and mo[0] else 'T2-Fast-v2'; extra = mo[1] if len(mo) > 1 else ''; T = time.time()
    d = dict(name=name, model=model, ctx=int(ctx), ub=int(ub), cache_mib=int(cache), lm=lm, share=share, extra=extra, vram_idle=int(smi('memory.used')), ram_free_before_gib=ram()); pid = ''
    try:
        a = f'-m {D}\\models\\Qwen4-35B-A3B-SubMoE-{model}-00001-of-00002.gguf --host 127.0.0.1 --port 8080 -ngl 99 -lzm auto -fa on -ctk q4_0 -ctv q4_0 -c {ctx} -b {max(int(ub), 512)} -ub {ub} --reasoning off -t 8 -np 1 -cram 0 -cmoe -lm {lm} --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0'
        if int(cache): a += f' --moe-cache-mib {cache} --moe-cache-cpu-share {share}'
        a += ' ' + extra
        if os.path.exists(DL + '/exp57.pid'): os.remove(DL + '/exp57.pid')
        subprocess.Popen(['timeout', '60', W + 'WindowsPowerShell/v1.0/powershell.exe', '-NoProfile', '-Command', f"(Start-Process -FilePath '{D}\\bin\\llama-server.exe' -ArgumentList '{a.strip()}' -WindowStyle Hidden -PassThru -RedirectStandardOutput '{D}\\exp57.log' -RedirectStandardError '{D}\\exp57.err.log').Id | Set-Content -Encoding ascii '{D}\\exp57.pid'"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)  # WSL keeps powershell waiting for the server, so do not wait for it
        for _ in range(30):
            time.sleep(1)
            if os.path.exists(DL + '/exp57.pid') and open(DL + '/exp57.pid').read().strip(): break
        pid = open(DL + '/exp57.pid').read().strip(); t = time.time()
        while True:
            try: urllib.request.urlopen(U + '/health', timeout=2); break
            except Exception: time.sleep(1)
            if time.time() - t > 15 and not ps(f'(Get-Process -Id {pid} -ErrorAction SilentlyContinue).Id'): raise RuntimeError('server did not start: ' + log()[-300:])
            if time.time() - t > 180: raise RuntimeError('no answer after 180 s')
        d['load_s'] = round(time.time() - t)
        if name.startswith('fill'):
            tk = []
            for f, c in TEXT: tk += post('/tokenize', {"content": f'\n\n# File: {f}\n' + c})['tokens']
            N = 120000 if int(ctx) > 100000 else 60000; h = N // 2; doc = post('/detokenize', {"tokens": tk[:h]})['content'] + '\n\nNote: the door code of the lab is ORCHID-7492.\n\n' + post('/detokenize', {"tokens": tk[h:N]})['content']
            m = [{"role": "user", "content": doc + '\n\nWhat is the door code of the lab? Answer with the code only.'}]
            with Sample() as s: t, ans = ask(m, 32, True)
            d.update(prompt_n=t['prompt_n'], prefill_tok_s=round(t['prompt_per_second'], 1), prefill_s=round(t['prompt_ms'] / 1000), needle='ORCHID-7492' in ans, answer=ans[:80], card=s.mean())
            for k in P: t, x = ask(m + [{"role": "assistant", "content": ans}, {"role": "user", "content": P[k]}], 256, True); d[k] = round(t['predicted_per_second'], 2); d[k + '_new_prompt'] = t['prompt_n']
        else:
            tk = []
            for f, c in TEXT[:12]: tk += post('/tokenize', {"content": c})['tokens']
            with Sample() as s: r = [post('/completion', {"prompt": tk[o:o + 8192], "n_predict": 1, "temperature": 0, "cache_prompt": False})['timings'] for o in (0, 8192)]
            d.update(prefill_tok_s=[round(x['prompt_per_second'], 1) for x in r], prompt_n=[x['prompt_n'] for x in r], card=s.mean())
            ask([{"role": "user", "content": P['code']}], 256, False); ask([{"role": "user", "content": P['thai']}], 128, False)
            for k in P: d[k] = [round(ask([{"role": "user", "content": P[k]}], 200, False)[0]['predicted_per_second'], 2) for _ in range(2)]
        d['vram_mib'] = int(smi('memory.used')); d['ram_free_gib'] = ram()
    except Exception as x: d['err'] = repr(x)[:400]
    if pid: ps(f'Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue'); time.sleep(4)
    d['wall_s'] = round(time.time() - T); open(out, 'a').write(json.dumps(d, ensure_ascii=False) + '\n'); print(json.dumps(d, ensure_ascii=False), flush=True)
print('ALLDONE', flush=True)
