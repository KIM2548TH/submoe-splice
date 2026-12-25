# Draws the summary picture of Exp 56 from short.jsonl and filled.jsonl. figure.py OUT.html  (then: chrome --headless --screenshot=OUT.png --window-size=1200,1050 --force-device-scale-factor=2 OUT.html)
import json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); L = lambda f: {d['name']: d for d in map(json.loads, open(f'{R}/{f}'))}
s, f = L('short.jsonl'), L('filled.jsonl')['fill124k_nocache_ub1024']
bars = [('-ub 256', s['124k_nocache']['prefill2']), ('-ub 512', s['124k_nocache_ub512']['prefill2']), ('-ub 1024', s['124k_c0_ub1024']['prefill2'])]
fail = [d for n, d in s.items() if n.startswith('124k_c300_s80')]; assert len(fail) == 3 and all('out of VRAM' in d['err'] for d in fail)
assert [round(s[n]['prefill1']) for n in ('124k_nocache', '124k_nocache_ub512', '124k_c0_ub1024')] == [177, 280, 310]
top = max(v for _, v in bars); m, sec = divmod(f['prefill_s'], 60)
tiles = [(f'{m} min {sec} s', f"to read a real {f['prompt_n']:,}-token prompt"), (f"{f['code']:.0f} tok/s", 'writing code after that prompt'), (f"{f['vram_mib']:,} MiB", 'of the 4,096 MiB on the card used')]
rows = ''.join(f'<div class="n">{n}</div><div class="t"><i class="{"hi" if v == top else ""}" style="width:{v / top * 82:.2f}%"></i><b>{v:.0f}</b></div>' for n, v in bars)
rows += '<div class="n">-ub 256 + 300 MiB<br>expert cache</div><div class="t"><span class="x">&#10005;</span><em>Out of memory, 3 of 3 tries</em></div>'
html = f'''<!DOCTYPE html><meta charset="utf-8"><style>
:root{{--surface:#fff;--ink:#191919;--ink2:#5c5c5c;--hi:#257de0;--lo:#b9c3cf;--line:#e4e4e4;--bad:#c62f30}}
*{{box-sizing:border-box;margin:0}} body{{width:1200px;height:1050px;background:var(--surface);color:var(--ink);font-family:Roboto,"DejaVu Sans",sans-serif;padding:56px 60px}}
h1{{font-size:50px;line-height:1.14;font-weight:700}} .sub{{font-size:28px;color:var(--ink2);margin-top:14px}}
.tiles{{display:grid;grid-template-columns:1.25fr 1fr 1fr;gap:36px;margin:42px 0 44px;padding:32px 0;border-top:2px solid var(--line);border-bottom:2px solid var(--line)}}
.tiles b{{display:block;font-size:60px;font-weight:700;white-space:nowrap}} .tiles span{{display:block;font-size:26px;line-height:1.3;color:var(--ink2);margin-top:6px}}
h2{{font-size:32px;font-weight:700;margin-bottom:26px}} .g{{display:grid;grid-template-columns:290px 1fr;row-gap:26px;align-items:center}}
.n{{font-size:28px;line-height:1.2}} .t{{display:flex;align-items:center;height:44px;border-left:2px solid var(--ink2)}}
.t i{{display:block;height:30px;background:var(--lo);border-radius:0 6px 6px 0}} .t i.hi{{background:var(--hi)}} .t b{{font-size:34px;margin-left:16px}}
.x{{color:var(--bad);font-size:32px;margin-left:16px}} em{{font-style:normal;font-size:28px;margin-left:12px}}
.foot{{font-size:22px;line-height:1.45;color:var(--ink2);margin-top:44px}}</style>
<h1>Qwen4-35B-A3B on a 4 GB laptop: a bigger batch doubles the reading speed</h1><p class="sub">124K context, RTX 3050 Ti Laptop, 16 GB of RAM, llama.cpp CUDA</p>
<div class="tiles">{''.join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in tiles)}</div>
<h2>Reading speed by setting, tokens per second</h2><div class="g">{rows}</div>
<p class="foot">Top: long prompt with -ub 1024 and no expert cache, first of two runs. Bars: second of two 4,096-token prompts, one run per setting, no expert cache unless named. The first prompt is slower (177, 280 and 310) because the model is still being read from the SSD. Model: SubMoE-T2-Fast-v2 GGUF, experts in RAM (-cmoe).</p>'''
open(sys.argv[1], 'w').write(html); print(bars, tiles)
