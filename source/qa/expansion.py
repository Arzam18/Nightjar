"""Prove a Nightjar-to-Nightjar architecture expansion has the source
coefficients it should have before its first training step."""
from pathlib import Path
import hashlib,sys,json,struct
tag=sys.argv[1]
donor={'raptor':('vesper',1572864),'canopy':('halo',1310720)}[tag]
src=Path('net',donor[0],f'step-{donor[1]}.nnue')
target=Path('net',tag+sys.argv[2],'initial.nnue')
a=src.read_bytes();b=target.read_bytes();header='<8s6iQ'
x=struct.unpack(header,a[:40]);y=struct.unpack(header,b[:40])
assert x[0][:6]==b'NJUE02' and y[0][:6]==b'NJUE06' and y[6]==0 and x[1:6]==y[1:6]
width,regions,heads=x[1:4]
at=40+2*width*(768*regions+1+2*heads)+heads*4
assert a[40:at]==b[40:at]
# Check the old contact block in each of the four direction partitions.
part=9216*128*2;duos=2304*128*2;screen=4608*128*2
for i in range(4):assert a[at:at+part]==b[at+i*part:at+(i+1)*part]
assert a[at+part:at+part+duos]==b[at+4*part:at+4*part+duos]
begin=at+4*part+duos
assert b[begin:begin+screen]==bytes(screen)
assert a[at+part+duos:]==b[begin+screen:]
report=dict(parent=donor[0],source_step=x[6],arch=x[0][:6].decode(),expanded_arch=y[0][:6].decode(),original=hashlib.sha256(a).hexdigest(),expanded=hashlib.sha256(b).hexdigest(),unchanged_blocks=['all input transforms','bias','material heads','pawn duos','hidden layers','final coefficients'],contact_copies=4,zero_screen_rows=4608)
(target.parent/'lineage.json').write_text(json.dumps(report,indent=1))
print(tag,'verified exact expansion, original',report['original'],'all new screens neutral')
