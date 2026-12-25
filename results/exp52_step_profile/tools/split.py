# split.py LOG WORDS:STEPS WORDS:STEPS  : GPU time per written step of the two measured requests; writing starts at the first multiply over exactly the step's token count (2 with MTP, 1 without)
import re,collections,sys
L=open(sys.argv[1],errors='replace').read().split('\n'); a=[i for i,l in enumerate(L) if 'launch_slot_' in l]+[len(L)]
G=lambda k:'experts (cached on the card)' if 'MUL_MAT_ID' in k else 'plain multiply' if 'MUL_MAT' in k else 'DeltaNet core' if 'GATED_DELTA' in k or 'SSM' in k else 'attention core' if 'FLASH' in k else 'hyper-connection ops' if 'HC_' in k else 'small ops'
two='mtp' if len(sys.argv)<5 else sys.argv[4]
for j,ws in enumerate(sys.argv[2:4]):
    w,st=map(int,ws.split(':')); x,y=a[2+j],a[3+j]; pat=r'MUL_MAT_VEC .*\bn=2 ' if two=='mtp' else r'MUL_MAT_VEC .*\bn=1 '
    last=[i for i in range(x,y) if re.search(r'MUL_MAT_VEC .*\bn=4 k=2048',L[i])] if two!='mtp' else []
    s=next(i for i in range((last[-1] if last else x),y) if re.search(pat,L[i])); c=collections.Counter(); d=collections.Counter(); r=collections.Counter()
    for l in L[s:y]:
        m=re.match(r'(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us',l)
        if m: v=float(m[4])/1e3/st; c[G(m[1])]+=v; d[m[1][:80]]+=v; r[m[1][:80]]+=int(m[2])/st
    t=sum(c.values()); g=sum('Vulkan Timings' in l for l in L[s:y])/st
    print(f'== request {j+1}: {t:.2f} ms of card time per step, {g:.0f} hand-overs to the card per step'); [print(f'   {v:6.2f} ms {100*v/t:5.1f}% {k}') for k,v in c.most_common()]
    if j==0: [print(f'      {v:6.3f} ms {r[k]:5.1f}x {k}') for k,v in d.most_common(14)]
