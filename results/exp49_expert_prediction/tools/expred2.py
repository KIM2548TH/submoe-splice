# expred.py DIR TOKDIR LANG... : how well can the 8 experts of a layer be guessed before the layer runs? No training, only counting.
# First 40 % of each language = counting, next 10 % = choose settings, last 50 % = report. Recall@M = share of the 8 real experts inside the M guessed ones.
import sys,json,numpy as np
D,TK=sys.argv[1:3]; NL,NE,S=40,256,512; MS=(8,12,16,24,32,48); rng=np.random.default_rng(0)
def load(g):
    lim=int(16384)
    t=np.fromfile(f'{D}/top_{g}.bin',np.uint8).reshape(-1,NL,S,8).transpose(0,2,1,3).reshape(-1,NL,8); p=np.memmap(f'{D}/pred_{g}.bin',np.uint8,'r').reshape(-1,NL,S,5,32)
    return t[:lim],p[:lim//S],np.fromfile(f'{TK}/{g}.bin',np.int32)[:lim]
def main(g):
    top,pred,tok=load(g); T=len(top); a,b=int(T*.4)//S*S,int(T*.5)//S*S; X=np.zeros((T,NL,NE),np.float32); np.put_along_axis(X,top.astype(np.int64),1,2); cal,val,te=slice(0,a),slice(a,b),slice(b,T)
    f=(X[cal].sum(0)+.1)/(a+.1*NE/8); lf=np.log(f); out={}; keep={}
    def rec(sc,sl,l0=0):  # sc [t,NL,NE] -> recall at each M, layers l0..39
        q=sc[::3,l0:]; o=np.argpartition(-q,max(MS),2)[:,:,:max(MS)]; o=np.take_along_axis(o,np.argsort(-np.take_along_axis(q,o,2),2),2); h=np.take_along_axis(X[sl][::3,l0:],o,2).cumsum(2); return [round(float(h[:,:,m-1].mean()/8*100),1) for m in MS]
    def add(n,sc,l0=0): out[n]=rec(sc[te],te,l0)
    def pick(n,cand,l0=0):  # settings chosen on val only
        k=max(cand,key=lambda k:rec(cand[k][val],val,l0)[2]); add(f'{n} [{k}]',cand[k],l0); keep[n]=cand[k]; return cand[k]
    st=np.broadcast_to(lf,X.shape); add('always the most used experts',st)
    c={}
    for q in (.6,.8,.9,.96):
        s=np.zeros((NL,NE),np.float32); r=np.empty_like(X)
        for t in range(T): r[t]=s; s=q*s+(1-q)*X[t]
        c[q]=np.log(r+.02*f)
    pick('used in the last words, same layer',c)
    def coact(A,B,al=20.):  # sum of log P(e | e') over the 8 experts e' of A
        C=np.einsum('ti,tj->ij',A[cal],B[cal]); n=A[cal].sum(0)[:,None]; return A@np.log((C+al*f0)/(n+al))/8
    for lead in (1,2,4):
        r=st.copy()
        for l in range(lead,NL): f0=f[l]; r[:,l]=coact(X[:,l-lead],X[:,l])
        add(f'co-activation table, {lead} layer(s) ahead',r); keep[f'co{lead}']=r
    P=np.zeros_like(X); P[1:]=X[:-1]; r=st.copy()
    for l in range(NL): f0=f[l]; r[:,l]=coact(P[:,l],X[:,l])
    add('co-activation table from the previous word',r); keep['cot']=r
    # what the same token used before (counts only the past)
    u,ix=np.unique(tok,return_inverse=True); cnt=np.zeros((len(u),NL,NE),np.float32); n=np.zeros(len(u),np.float32); c={al:np.empty_like(X) for al in (1.,4.)}; seen=np.zeros(T,bool)
    for t in range(T):
        i=ix[t]; seen[t]=n[i]>0
        for al in c: c[al][t]=np.log((cnt[i]+al*f)/(n[i]+al))
        cnt[i]+=X[t]; n[i]+=1
    pick('same word seen before',c); out['(words seen before, % of test)']=round(float(seen[te].mean()*100),1); del c,cnt
    # branches: cluster whole 40-layer routes, then follow the branch that fits the layers seen so far
    F=X[cal].reshape(a,-1); c={}
    for K in (32,128):
        M=F[rng.choice(a,K,False)].copy()
        for _ in range(12):
            z=(F@(M/np.linalg.norm(M,axis=1,keepdims=True)).T).argmax(1); M=np.stack([F[z==k].mean(0) if (z==k).any() else F[rng.integers(a)] for k in range(K)])
        nk=np.bincount(z,minlength=K); th=(M*nk[:,None]+8*f.reshape(-1))/(nk[:,None]+8); lt=np.log(th).reshape(K,NL,NE)
        ll=np.einsum('tle,kle->tlk',X,lt,optimize=True).cumsum(1)
        for tp in (.05,.2):
            for lead in (1,):
                q=np.zeros((T,NL,K),np.float32); q[:,lead:]=ll[:,:-lead]*tp; q+=np.log(nk+1); q=np.exp(q-q.max(2,keepdims=True)); q/=q.sum(2,keepdims=True); c[f'{K} branches, sharpness {tp}']=np.log(np.einsum('tlk,kle->tle',q,th.reshape(K,NL,NE),optimize=True))
    pick('branches of experts',c); del F,c,ll,q
    z=lambda s:s-np.log(np.exp(s).sum(2,keepdims=True)); lw=(z(keep['used in the last words, same layer'])+z(keep['same word seen before']))/2; add('A = last words + same word (known before the word starts)',lw)
    def mix(n,base,sc,ws):  # does sc add anything? its weight is chosen on val, 0 allowed
        k=max(ws,key=lambda w:rec((base+w*sc)[val],val)[2]); r=base+k*sc; add(f'{n} [weight {k}]',r); return r
    W=(0,.05,.1,.2,.4,.8); br=z(keep['branches of experts'])
    mix('A + co-activation from the previous word',lw,z(keep['cot']),W); mix('A + co-activation, 2 layers ahead',lw,z(keep['co2']),W); ab=mix('A + branches',lw,br,W); mix('A + co-activation, 1 layer ahead',lw,z(keep['co1']),W)
    # whole groups inside a layer, built from co-use, scored with A: the fairest chance for groups
    p=np.exp(lw)
    for size in (2,4,8):
        gs=np.empty_like(X); intra=[]
        for l in range(NL):
            C=X[cal][:,l].T@X[cal][:,l]; L=C/np.sqrt(np.outer(C.diagonal()+1,C.diagonal()+1)); np.fill_diagonal(L,0); left=set(range(NE)); G=[]
            for s0 in np.argsort(-C.diagonal()):
                if s0 not in left: continue
                m=[s0]; left.discard(s0)
                while len(m)<size: r=np.array(sorted(left)); e=r[L[np.ix_(r,m)].sum(1).argmax()]; m.append(e); left.discard(e)
                G.append(m)
            for m in G: gs[:,l,m]=p[:,l][:,m].sum(1,keepdims=True)
            gs[:,l]+=1e-6*p[:,l]; h=np.stack([X[te][:,l][:,m].sum(1) for m in G],1); intra.append(h[h>0].mean())
        add(f'A, but fetching whole groups of {size} ({np.mean(intra):.2f} used per touched group)',gs)
    for k in (1,2,3,4):
        r=np.full(X.shape,-9.,np.float32); q=np.asarray(pred).transpose(0,2,1,3,4).reshape(T,NL,5,32)
        for l in range(k,NL): np.put_along_axis(r[:,l],q[:,l-k,k].astype(np.int64),-.12*np.arange(32,dtype=np.float32)[None],1)
        r=np.maximum(r,-5); keep[f'g{k}']=mix(f'next router, {k} layer(s) ahead + A',r,lw,(.25,.5,1.,2.)); 
        if k<3: mix(f'   the same + branches',keep[f'g{k}'],br,W)
    top.tofile(f'{D}/simtop_{g}.bin')
    def lst(n,sc): o=np.argpartition(-sc,32,2)[:,:,:32]; np.take_along_axis(o,np.argsort(-np.take_along_axis(sc,o,2),2),2).astype(np.uint8).tofile(f'{D}/list_{n}_{g}.bin')
    lst('A',lw); lst('AB',ab)
    for k in (1,2,4): lst(f'gate{k}',keep[f'g{k}'])
    return g,T,out
if __name__=='__main__':
    g,T,o=main(sys.argv[3]); print(f'== {g}, {T} tokens; recall at',MS); [print(f'{k:62}',v) for k,v in o.items()]; json.dump(o,open(f'{D}/recall2_{g}.json','w'))
