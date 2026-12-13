"""Offline, CPU-only sanity check of a complete AdamW state before loading it."""
from pathlib import Path
import sys,struct,hashlib,numpy as np
p=Path(sys.argv[1])
file=p/'resume.bin'
h=int(sys.argv[2]);b=int(sys.argv[3]);ob=8
with file.open('rb') as f:
    magic,step,ident,total=struct.unpack('<QQQQ',f.read(32))
assert magic==0x4e4a545241494e31 and 0<step<5000000
ft=h*768*b
base=ft+h+ob*(2*h+1)
size=total-768*h-2*h-1
assert size>=base and file.stat().st_size==32+(3*total+size)*4
m=np.memmap(file,dtype='<f4',mode='r',offset=32)
arrays=[m[i*total:(i+1)*total] for i in range(3)]+[m[3*total:]]
for i,v in enumerate(arrays):
    assert np.isfinite(v).all() and np.any(v)
    print(i,len(v),float(v.min()),float(v.max()))
assert arrays[2].min()>=0
weights=arrays[0];actual=arrays[3]
for house in range(b):
    lo=house*h*768
    assert np.max(np.abs(weights[lo:lo+768*h]+weights[size:size+768*h]-actual[lo:lo+768*h]))<.00001
for k in range(8):
    lo=ft+h+k*(2*h+1)
    assert np.max(np.abs(np.clip(weights[lo:lo+2*h+1]+weights[size+768*h:],-.789,.789)-actual[lo:lo+2*h+1]))<.00001
snap=p/f'step-{step}.nnue'
if snap.exists():
    q=np.memmap(snap,dtype='<i2',mode='r',offset=40,shape=ft+h)
    assert np.array_equal(q,np.rint(255*actual[:ft+h]).astype('<i2'))
    print('Export agrees with checkpoint')
print('Verified optimizer, factorization and weights at step',step)

