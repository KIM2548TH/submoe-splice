# Draws the picture of Exp 58 from steps.jsonl. figure.py OUT.html [skip]  Without 'skip' the skip row is left out and the picture is 910 high instead of 1130.  (then: chrome --headless --screenshot=OUT.png --window-size=1200,1130 --force-device-scale-factor=2 OUT.html)
import json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); D = [json.loads(l) for l in open(f'{R}/steps.jsonl')]
G = {k: [d for d in D if d['name'].startswith(k) and 'tok_s' in d] for k in ('default', 'script', 'skip')}; assert all(len(v) == 2 for v in G.values()), {k: len(v) for k, v in G.items()}
mean = lambda k, f: sum(f(d) for d in G[k]) / 2
S = 'skip' in sys.argv[2:]; H = 1130 if S else 910; K = list(G)[:3 if S else 2]
W = {k: mean(k, lambda d: d['tok_s']) for k in K}; P = {k: mean(k, lambda d: d['read'][1]) for k in K}
N = {'default': 'llama.cpp defaults', 'script': 'With the script<br>(submoe-serve)', 'skip': 'Script + skip patch<br>(skips 22 % of rows)'}
def rows(v, hi):
    top = max(v.values()); return ''.join(f'<div class="n">{N[k]}</div><div class="t"><i class="{"hi" if k == hi else ""}" style="width:{x / top * 84:.2f}%"></i><b>{x:.0f}</b></div>' for k, x in v.items())
rng = lambda k: ' and '.join(f"{d['tok_s']:.1f}" for d in G[k])
css = open(f'{R}/../exp56_laptop_v2/tools/figure.py').read().split('<style>')[1].split('</style>')[0].replace('{{', '{').replace('}}', '}').replace('height:1050px', f'height:{H}px').replace('290px 1fr;row-gap:26px', '300px 1fr;row-gap:20px')
html = f'''<!DOCTYPE html><meta charset="utf-8"><style>{css} h2{{margin-top:38px;margin-bottom:22px}} hr{{border:0;border-top:2px solid var(--line);margin-top:36px}}</style>
<h1>Same 4 GB laptop, same model: the script makes it write {W["script"] / W["default"]:.1f}&times; as fast</h1><p class="sub">Qwen4-35B-A3B, 64K context, RTX 3050 Ti Laptop, 16 GB of RAM</p><hr>
<h2>Writing speed, tokens per second</h2><div class="g">{rows(W, "script")}</div>
<h2>Reading speed, tokens per second</h2><div class="g">{rows(P, "script")}</div>
<p class="foot">Average of two starts per row, order mirrored. Writing: code, SQL, Thai and English prompts, 160 tokens each ({"; ".join(map(rng, K))}). Reading: second of two 4,096-token prompts. Defaults: llama-server with only -c 65536. The script adds a 700 MiB expert cache, one-word guessing (MTP) and a smaller KV cache. Model: SubMoE-T2-Fast-v2.</p>'''
open(sys.argv[1], 'w').write(html); print({k: (round(W[k], 2), round(P[k], 1), round(mean(k, lambda d: d['ms_per_step']), 2)) for k in K}, 'script/default', round(W['script'] / W['default'], 3))
