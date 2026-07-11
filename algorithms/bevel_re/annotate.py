import re, struct, sys
def hexd(h):
    try: return struct.unpack('<d', struct.pack('<Q', int(h,16)))[0]
    except: return None
def annotate(block):
    out=[]
    consts=set()
    for line in block.split('\n'):
        # decode 16-hex-digit double immediates
        for m in re.findall(r'0x[0-9a-fA-F]{16}', line):
            d=hexd(m)
            if d is not None and d==d and abs(d)<1e9 and (d==0 or abs(d)>1e-9):
                line=line.replace(m, f"{m}/*={d:g}*/")
                if d!=0: consts.add(round(d,10))
        # collect decimal literals
        for m in re.findall(r'(?<![\w.])\d+\.\d+(?:e[-+]?\d+)?', line):
            try:
                v=float(m)
                if v!=0: consts.add(round(v,10))
            except: pass
        out.append(line)
    return '\n'.join(out), sorted(consts)
if __name__=='__main__':
    txt=open('/tmp/bevel_calc.c').read()
    blocks=txt.split('// ===== ')
    targets=sys.argv[1:] or ['1000b6dd0','1010c2bcc']
    for t in targets:
        blk=[b for b in blocks if b.startswith(t)]
        if not blk: print("not found",t); continue
        ann,consts=annotate(blk[0])
        open(f'/tmp/fn_{t}.c','w').write('// ===== '+ann)
        print(f"\n##### {t}: distinct numeric constants ({len(consts)}):")
        print('  '+', '.join(f'{c:g}' for c in consts))
