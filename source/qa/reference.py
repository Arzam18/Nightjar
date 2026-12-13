"""Independent integer inference for a Nightjar base NNUE, without CUDA or the C++ evaluator."""
from pathlib import Path
import sys,struct,numpy as np,math,hashlib
net=Path(sys.argv[1])
with net.open("rb") as f:
    ident,H,B,O,qa,qb,trained,sig=struct.unpack("<8s6iQ",f.read(40))
    assert ident.startswith(b'NJUE01') and H in (512,768,1024,1536)
    ft=np.fromfile(f,'<i2',768*B*H).reshape(B,768,H)
    bias=np.fromfile(f,'<i2',H)
    out=np.fromfile(f,'<i2',O*2*H).reshape(O,2,H).astype(np.int64)
    offset=np.fromfile(f,'<i4',O)
    assert not f.read()
source=Path(sys.argv[3]) if len(sys.argv)>3 and sys.argv[3] else Path("data/packed/c96_00.nj")
sample=source.open('rb').read(4096*32)
y=np.zeros((4096,4),dtype='<f4')
classes=[[0,1,2,3],[4,5,6,7],[8,8,9,9],[10,10,11,11],[12,12,13,13],[12,12,13,13],[14,14,15,15],[14,14,15,15]]
for i in range(4096):
    occ,b0,b1,label,result,wk,bk,n,ply,half=struct.unpack_from('<QQQh6B',sample,i*32)
    assert n==occ.bit_count() and 2<=n<=32 and result in (0,1,2,4,5,6)
    squares=[k for k in range(64) if occ>>k&1]
    pieces=[((b0|(b1<<64))>>(4*k))&15 for k in range(n)]
    assert squares[pieces.index(5)]==wk and squares[pieces.index(11)]==bk
    phase=max(0,n-5)*8//28
    score=int(offset[phase])
    for side,king in enumerate([wk,bk]):
        flip=side*56+(7 if king%8>=4 else 0)
        k=king^flip
        ix=[((pc+6*side)%12)*64+(sq^flip) for pc,sq in zip(pieces,squares)]
        pre=ft[classes[k//8][k%8]%B,ix,:].sum(axis=0,dtype=np.int64)+bias
        clipped=np.clip(pre,0,qa)
        score+=int((clipped*clipped)@out[phase,side^(result>>2)])
    network=score/(qa*qa*qb);pred=1/(1+math.exp(-network))
    truth=1/(1+math.exp(-label/400));game=(result&3)/2
    y[i]=[(pred-truth)**2,(pred-game)**2,(pred-.8*truth-.2*game)**2,network]
dest=Path(sys.argv[2]);dest.write_bytes(sample+y.tobytes())
print(net,'steps',trained,'MSE',y.mean(axis=0)[:3],'sha256',hashlib.sha256(net.read_bytes()).hexdigest())
