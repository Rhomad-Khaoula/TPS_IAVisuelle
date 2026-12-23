"""Télécharge uniquement les maillages de chaise du profil réduit."""
import io,zipfile,urllib.request,zlib,struct,concurrent.futures,os
from pathlib import Path
url="https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
size=473402300
def fetch(a,b):
    req=urllib.request.Request(url,headers={"Range":f"bytes={a}-{b}"})
    with urllib.request.urlopen(req,timeout=120) as r:
        if r.status!=206: raise RuntimeError("Range non pris en charge")
        return r.read()
class Remote(io.RawIOBase):
    def __init__(self): self.pos=0
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else size+offset
        return self.pos
    def read(self,n=-1):
        n=size-self.pos if n<0 else min(n,size-self.pos)
        if n<=0: return b""
        a=self.pos; self.pos+=n
        return fetch(a,a+n-1)
with zipfile.ZipFile(Remote()) as z:
    files=[i for i in z.infolist() if i.filename.endswith(".off") and "/chair/" in i.filename]
    chosen=[]
    for split,n in [("train",64),("test",16)]:
        chosen+=sorted([i for i in files if f"/{split}/" in i.filename],key=lambda i:i.filename)[:n]
    print("Maillages",len(chosen),flush=True)
    def save(i):
        out=Path("data/chairs_off")/Path(i.filename).parent.name/Path(i.filename).name
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists(): return
        raw=fetch(i.header_offset,i.header_offset+30+len(i.filename.encode())+len(i.extra)+i.compress_size+100)
        namelen,extra=struct.unpack_from("<HH",raw,26)
        start=30+namelen+extra
        compressed=raw[start:start+i.compress_size]
        data=zlib.decompress(compressed,-15) if i.compress_type==8 else compressed
        if zlib.crc32(data)&0xffffffff != i.CRC: raise ValueError(i.filename)
        out.write_bytes(data)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(save,chosen))
print("Maillages disponibles",flush=True)
