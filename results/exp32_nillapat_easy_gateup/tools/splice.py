# splice.py OUT BASE GATEUP_SRC_or_- DOWN_DIR_or_- : new shard 1 = BASE, with layers 0-39 gate/up copied from GATEUP_SRC and down_exps from DOWN_DIR (Q8_0 raw)
import os,struct,sys
def hdr(p):
    f=open(p,'rb'); assert f.read(4)==b'GGUF'; ver,nt,nk=struct.unpack('<IQQ',f.read(20)); al=32; S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    s=lambda: f.read(struct.unpack('<Q',f.read(8))[0])
    def val(t):
        if t==8: return s()
        if t==9:
            e,n=struct.unpack('<IQ',f.read(12))
            if e in S: f.seek(S[e]*n,1)
            else:
                for _ in range(n): val(e)
            return None
        return f.read(S[t])
    a=f.tell()
    for _ in range(nk):
        k=s(); v=val(struct.unpack('<I',f.read(4))[0])
        if k==b'general.alignment': al=struct.unpack('<I',v)[0]
    b=f.tell(); T=[]
    for _ in range(nt):
        n=s().decode(); d=struct.unpack('<I',f.read(4))[0]; ne=struct.unpack(f'<{d}Q',f.read(8*d)); ty,off=struct.unpack('<IQ',f.read(12)); T.append([n,ne,ty,off])
    base=(f.tell()+al-1)//al*al; f.seek(a); kv=f.read(b-a); end=os.path.getsize(p)
    o=sorted(t[3] for t in T)+[end-base]; nx={x:y-x for x,y in zip(o,o[1:])}
    return dict(p=p,ver=ver,nk=nk,kv=kv,al=al,T={t[0]:(t[1],t[2],base+t[3],nx[t[3]]) for t in T},order=[t[0] for t in T])
out,bp,gp,dd=sys.argv[1:5]; B=hdr(bp); G=hdr(gp) if gp!='-' else None; R=[]
for n in B['order']:
    ne,ty,at,sz=B['T'][n]; src=B['p']
    p=n.split('.'); ex=len(p)>2 and p[0]=='blk' and int(p[1])<40 and p[2].endswith('_exps')
    if ex and G and p[2] in('ffn_gate_exps','ffn_up_exps'):
        g=G['T'][n]; assert g[0]==ne; ne,ty,at,sz=g; src=G['p']
    if ex and dd!='-' and p[2]=='ffn_down_exps':
        src=f'{dd}/{n}.bin'; at=0; ty=8; sz=os.path.getsize(src); assert sz==ne[0]*ne[1]*ne[2]//32*34,(n,ne,sz)
    R.append((n,ne,ty,src,at,sz))
assert sum(r[5] for r in R)<40e9; al=B["al"]; pad=lambda x:(x+al-1)//al*al; info=b''; off=0
for n,ne,ty,_,_,sz in R:
    e=n.encode(); info+=struct.pack('<Q',len(e))+e+struct.pack(f'<I{len(ne)}QIQ',len(ne),*ne,ty,off); off+=pad(sz)
with open(out+'.p','wb') as w:
    w.write(b'GGUF'+struct.pack('<IQQ',B['ver'],len(R),B['nk'])+B['kv']+info); w.write(b'\0'*(pad(w.tell())-w.tell()))
    for n,ne,ty,src,at,sz in R:
        with open(src,'rb') as f:
            f.seek(at); left=sz
            while left: d=f.read(min(left,1<<26)); assert d; w.write(d); left-=len(d)
        w.write(b'\0'*(pad(sz)-sz))
os.rename(out+'.p',out); L=[r for r in R if '_exps' in r[0]]
print('WROTE',out,round(os.path.getsize(out)/1e9,2),'GB;',sum(r[3]!=B['p'] for r in R),'tensors replaced of',len(L),'expert tensors',flush=True)
