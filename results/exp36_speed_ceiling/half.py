# half.py IN_SHARD1 OUT_SHARD1 : speed-only dummy. Every expert keeps its first 256 of 512 neurons (gate/up rows, down columns), bytes copied as is, no requantizing.
# Output text is nonsense by design: this only bounds the speed of a perfect, free neuron predictor that skips 50% of gate, up and down.
import sys,os,struct
sys.argv,(I,O)=['x','a','b','c','d'],sys.argv[1:3]
exec(open(os.path.expanduser('~/submoe_bench/splice.py')).read().split('out,bp,gp,dd=')[0])
B=hdr(I)
k=b'qwen4exp.expert_feed_forward_length'; at=B['kv'].index(k)+len(k); assert struct.unpack('<II',B['kv'][at:at+8])==(4,512)
kv=B['kv'][:at+4]+struct.pack('<I',256)+B['kv'][at+8:]
al=B['al']; pad=lambda x:(x+al-1)//al*al; R=[]; full=half=0
for n in B['order']:
    ne,ty,a,sz=B['T'][n]; new,mode=ne,None
    if n.endswith('_exps.weight'):
        rows=ne[1]*ne[2]; rowb=sz//rows; tot=rowb*rows; assert 0<=sz-tot<al, (n,ty,sz)   # header size minus alignment padding
        if n.endswith('ffn_down_exps.weight'): new=(256,ne[1],ne[2]); mode=('down',rowb); assert rowb%2==0
        else: new=(ne[0],256,ne[2]); mode=('row',rowb)
        full+=tot; half+=tot//2; sz2=tot//2
    else: sz2=sz
    R.append((n,ne,new,ty,a,sz2,mode))
info=b''; off=0
for n,_,ne,ty,_,sz,_ in R:
    e=n.encode(); info+=struct.pack('<Q',len(e))+e+struct.pack(f'<I{len(ne)}QIQ',len(ne),*ne,ty,off); off+=pad(sz)
assert off<30e9
f=open(I,'rb')
with open(O+'.p','wb') as w:
    w.write(b'GGUF'+struct.pack('<IQQ',B['ver'],len(R),B['nk'])+kv+info); w.write(b'\0'*(pad(w.tell())-w.tell()))
    for n,ne,_,ty,a,sz,mode in R:
        if mode is None:
            f.seek(a); left=sz
            while left: d=f.read(min(left,1<<26)); assert d; w.write(d); left-=len(d)
        else:
            m,rb=mode
            for e in range(ne[2]):
                f.seek(a+e*ne[1]*rb)
                if m=='row': w.write(f.read(256*rb))
                else:
                    x=f.read(ne[1]*rb); h=rb//2; w.write(b''.join([x[i*rb:i*rb+h] for i in range(ne[1])]))
        w.write(b'\0'*(pad(sz)-sz))
os.rename(O+'.p',O); print('WROTE',os.path.basename(O),round(os.path.getsize(O)/1e9,2),'GB; expert bytes',round(full/1e9,2),'->',round(half/1e9,2),flush=True)
