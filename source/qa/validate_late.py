"""Independent NumPy encoder of the average of five unrounded network states.
Check each parameter block and the tensor transposition, not just sample moves.
"""
import hashlib,json,struct,sys
from pathlib import Path
import numpy as np
folder=Path('net')/(sys.argv[1]+'-late')
network=folder/'best.nnue'
def filehash(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
with network.open('rb') as f:
 magic,h,b,o,qa,qb,step,signature=struct.unpack('<8s6iQ',f.read(40))
assert h in (1024,1536,2048) and b==16 and o==8 and qa==255 and qb==160
links={b'NJUE02':11520,b'NJUE04':39168,b'NJUE05':16128,b'NJUE06':43776}[magic[:6]]
ft=(b*768+1)*h
a=ft+o*(2*h+1);c=a+128*links;d=c+16*o*h;e=d+16*o
n=e+1088*o
total=np.zeros(n,dtype='f8')
runs=set();history=[]
for k in range(step-4*30720,step+1,30720):
 p=folder/('batch-%d.f32'%k)
 fields=p.with_suffix('.f32.txt').read_text(encoding='ascii').strip().split()
 assert int(fields[0])==k and fields[3].lower()==filehash(p)
 runs.add(fields[1]);raw=np.memmap(p,dtype='<f4',mode='r')
 assert raw.size==n and np.isfinite(raw).all()
 total+=raw
 history.append(dict(step=k,sha256=fields[3].lower()))
assert len(runs)==1
m=(total/5).astype('<f4')
def q(v,scale,dtype='<i2'):return np.rint(v*np.float32(scale)).astype(dtype)
head=m[ft:a].reshape(o,2*h+1)
offset=head[:,-1].astype('f8')*qa*qa*qb
bias=np.copysign(np.floor(np.abs(offset)+.5),offset).astype('<i4')
layer=q(m[c:d],512,'i1').reshape(o,16,h//4,4).transpose(0,2,1,3)
parts=[q(m[:ft],255),q(head[:,:-1],160),bias,q(m[a:c],255),layer,q(m[d:e],512*127,'<i4'),m[e:]]
with network.open('rb')as f:
 f.seek(40)
 for v in parts:
  expected=v.tobytes()
  assert expected==f.read(len(expected))
 assert not f.read(1)
final=folder.parent/sys.argv[1]/('step-%d.nnue'%step)
record=dict(model=filehash(network),training_run=sys.argv[1],parameters=n,final_export=filehash(final),slices=history)
(folder/'average.json').write_text(json.dumps(record,indent=1))
print('Independent quantization matches the full payload',n,'parameters',record['model'])

