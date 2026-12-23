import struct,urllib.request,sys,json,collections
from concurrent.futures import ThreadPoolExecutor
T={0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',42:'Q2_0'}
B={'Q2_K':2.625,'Q3_K':3.4375,'Q4_K':4.5,'IQ2_XXS':2.0625,'IQ2_XS':2.3125,'IQ3_XXS':3.0625,'IQ1_S':1.5625,'IQ3_S':3.4375,'IQ2_S':2.5625,'IQ4_XS':4.25,'IQ1_M':1.75,'Q4_0':4.5,'Q5_K':5.5,'Q6_K':6.5625,'Q8_0':8.5,'Q2_0':2.25}
def hdr(url):
    b=urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-41943039'}),timeout=60).read()
    p=4; v,nt,nk=struct.unpack_from('<IQQ',b,p); p+=20
    S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def st():
        nonlocal p
        n=struct.unpack_from('<Q',b,p)[0]; p+=8+n; return b[p-n:p].decode('utf8','replace')
    def sk(t):
        nonlocal p
        if t==8: return st()
        if t==9:
            e,c=struct.unpack_from('<IQ',b,p); p+=12
            if e in S: p+=S[e]*c
            else:
                for _ in range(c): sk(e)
        else: p+=S[t]
    for _ in range(nk): st(); t=struct.unpack_from('<I',b,p)[0]; p+=4; sk(t)
    r={}
    for _ in range(nt):
        n=st(); d=struct.unpack_from('<I',b,p)[0]; p+=4; dim=struct.unpack_from(f'<{d}Q',b,p); p+=8*d; t,o=struct.unpack_from('<IQ',b,p); p+=12; r[n]=(dim,T.get(t,t),o)
    return r
I='https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-%s-00001-of-00002.gguf'
U={k:I%k for k in('IQ2_S','Q2_K_XL','Q3_K_XXS','Q3_K','Q4_K_S')}; U['T2']='https://huggingface.co/KIM2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF/resolve/main/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf'
with ThreadPoolExecutor(6) as ex: H=dict(zip(U,ex.map(hdr,U.values())))
json.dump(H,open(sys.argv[1],'w'))
for k,h in H.items():
    print('==',k,len(h),'tensors')
    for part in('gate','up','down'):
        c=collections.Counter(t for n,(d,t,o) in h.items() if n.startswith('blk.') and f'.ffn_{part}_exps.' in n and int(n.split('.')[1])<40)
        print('  ',part,dict(c),'avg bpw',round(sum(B.get(t,0)*n for t,n in c.items())/max(1,sum(c.values())),3))
    c=collections.Counter(t for n,(d,t,o) in h.items() if '_exps.' not in n and len(d)>1); print('   other',dict(c))
