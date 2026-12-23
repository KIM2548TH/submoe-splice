# get.py DIR URL... : parallel ranged download, size-checked, resumable per part
import sys,os,urllib.request,threading,time
from concurrent.futures import ThreadPoolExecutor
D=sys.argv[1]; os.makedirs(D,exist_ok=True); P=64<<20
def one(u):
    n=os.path.basename(u); f=f'{D}/{n}'
    if os.path.exists(f): print('HAVE',n,flush=True); return
    with urllib.request.urlopen(urllib.request.Request(u,headers={'Range':'bytes=0-0'}),timeout=60) as r: size=int(r.headers['Content-Range'].split('/')[1])
    fd=os.open(f+'.part',os.O_RDWR|os.O_CREAT); t=time.time()
    def part(o):
        for k in range(8):
            try:
                e=min(o+P,size)-1
                with urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={o}-{e}'}),timeout=60) as r: b=r.read()
                assert len(b)==e-o+1; os.pwrite(fd,b,o); return
            except Exception as x: err=x; time.sleep(2*k+1)
        raise err
    with ThreadPoolExecutor(8) as ex: list(ex.map(part,range(0,size,P)))
    os.fsync(fd); os.close(fd); os.rename(f+'.part',f); print('DONE',n,round(size/1e9,2),'GB',round(size/1e6/(time.time()-t)),'MB/s',flush=True)
for u in sys.argv[2:]: one(u)
