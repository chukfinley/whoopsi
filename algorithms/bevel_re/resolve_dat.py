import struct, sys
DATA=open('/home/user/git/whoop/research/bevel/extracted/Payload/Superset.app/Superset','rb').read()
# section table: paddr vaddr size  (from r2 iS)
SECS=[]
for ln in open('/tmp/sections.txt'):
    p=ln.split()
    if len(p)<3: continue
    try: paddr=int(p[0],16); vaddr=int(p[1],16); size=int(p[2],16)
    except: continue
    SECS.append((vaddr,vaddr+size,paddr))
def v2o(vaddr):
    for v0,v1,p in SECS:
        if v0<=vaddr<v1: return p+(vaddr-v0)
    return None
def dbl(vaddr):
    o=v2o(vaddr)
    if o is None or o+8>len(DATA): return None
    return struct.unpack_from('<d',DATA,o)[0]
def flt(vaddr):
    o=v2o(vaddr)
    if o is None or o+4>len(DATA): return None
    return struct.unpack_from('<f',DATA,o)[0]
if __name__=='__main__':
    for a in sys.argv[1:]:
        va=int(a,16)
        print(f"{a}: double={dbl(va)}  float={flt(va)}")
