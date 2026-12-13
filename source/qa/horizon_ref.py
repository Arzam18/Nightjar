"""Independent NumPy implementation of Nightjar's extended inference.
Does not use generated code from either the CUDA trainer or the UCI engine.
"""
from pathlib import Path
import sys,math,struct,hashlib
import numpy as np
net=Path(sys.argv[1])
with net.open("rb") as f:
    ident,H,B,O,qa,qb,trained,sig=struct.unpack("<8s6iQ",f.read(40))
    assert ident[:6] in (b'NJUE02',b'NJUE03',b'NJUE04',b'NJUE05',b'NJUE06') and H%512==0 and B in (1,2,4,8,16) and O==8
    def get(t,*s):
        return np.fromfile(f,t,int(np.prod(s))).reshape(s)
    ft=get('<i2',B,768,H);bias=get('<i2',H)
    out=get('<i2',O,2,H).astype(np.int64);offset=get('<i4',O)
    prefix={b'NJUE02':9216,b'NJUE03':0,b'NJUE04':36864,b'NJUE05':9216,b'NJUE06':36864}[ident[:6]]
    feat=get('<i2',prefix+2304+(4608 if ident[:6] in (b'NJUE05',b'NJUE06') else 0),128)
    w1=get('int8',O,H//4,16,4).transpose(0,2,1,3).copy().reshape(O,16,H).astype(np.int64)
    bias1=get('<i4',O,16);w2=get('<f4',O,32,32).astype(float)
    b2=get('<f4',O,32);w3=get('<f4',O,32)
    assert not f.read()
hor=[0,1,2,3,4,5,6,7,8,8,9,9,10,10,11,11,12,12,13,13,12,12,13,13,14,14,15,15,14,14,15,15]
def threatened(board):
    for a,p in board.items():
        x,y=a%8,a//8
        ks=p%6
        if ks in (0,1,5):
            delta=([(-1,-1),(1,-1)] if p==6 else [(-1,1),(1,1)]) if ks==0 else ([(-1,2),(1,2),(-2,1),(2,1),(-1,-2),(1,-2),(-2,-1),(2,-1)] if ks==1 else [(m,n) for m in range(-1,2) for n in range(-1,2) if m or n])
            for u,v in delta:
                b=(y+v)*8+x+u
                if 0<=x+u<8 and 0<=y+v<8 and b in board:yield a,b
        else:
            rays=[]
            if ks!=2:rays.extend([(0,1),(0,-1),(1,0),(-1,0)])
            if ks!=3:rays.extend([(1,1),(-1,1),(1,-1),(-1,-1)])
            for u,v in rays:
                xx,yy=x+u,y+v
                while 0<=xx<8 and 0<=yy<8:
                    b=yy*8+xx
                    if b in board:
                        yield a,b
                        break
                    xx+=u;yy+=v
def indices(board):
    if prefix:
        for a,b in threatened(board):
            rot=0
            if prefix==36864:
                row=(b//8)-(a//8)
                col=(b%8)-(a%8)
                if row==0:rot=2 if col>0 else 3
                elif col==0:rot=0 if row>0 else 1
                elif row>0:rot=3 if col>0 else 2
                else:rot=1 if col>0 else 0
            yield rot*9216+768*board[a]+64*board[b]+b
    if ident[:6] in (b'NJUE05',b'NJUE06'):
        # Walk from each king rather than enumerating all pairs as on GPU.
        for k,pc in board.items():
            if pc%6!=5:continue
            for dx,dy in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)):
                x,y=k%8+dx,k//8+dy
                screen=None
                while 0<=x<8 and 0<=y<8:
                    sq=8*y+x
                    if sq in board:
                        if screen is None:screen=sq
                        else:
                            slider=board[sq]
                            if slider//6!=pc//6 and slider%6 in (4,2 if dx and dy else 3):
                                cluster=slider%6-2+3*(slider//6)
                                yield prefix+2304+(12*cluster+board[screen])*64+screen
                            break
                    x+=dx;y+=dy
    pawns=sorted([s for s,p in board.items() if p%6==0],key=lambda z:(z%8,z//8))
    for i,a in enumerate(pawns):
        for b in pawns[i+1:]:
            df=b%8-a%8
            if df>1:break
            yield prefix+(a%8)*288+df*144+24*(a//8-1)+4*(b//8-1)+2*(board[a]//6)+board[b]//6
source=Path(sys.argv[3]) if len(sys.argv)>3 and sys.argv[3] else Path('data/packed/c96_00.nj')
sample=source.open('rb').read(4096*32)
y=np.zeros((4096,4),dtype='<f4')
if len(sys.argv)>4:active=np.zeros((8192,H//2),dtype=np.bool_)
for i in range(4096):
    occ,b0,b1,label,result,wk,bk,n,ply,half=struct.unpack_from('<QQQh6B',sample,i*32)
    assert n==occ.bit_count()
    squares=[k for k in range(64) if occ>>k&1]
    pieces=[((b0|(b1<<64))>>(4*k))&15 for k in range(n)]
    phase=max(0,n-5)*8//28
    score=int(offset[phase])
    x=[None,None]
    for side,king in enumerate([wk,bk]):
        flip=side*56+(7 if king%8>=4 else 0)
        k=king^flip
        b={sq^flip:(p+6*side)%12 for sq,p in zip(squares,pieces)}
        ix=[p*64+s for s,p in b.items()]
        pre=ft[hor[k//8*4+k%8]%B,ix].sum(0,dtype=np.int64)+bias
        pre[:128]+=feat[list(indices(b)),:].sum(0,dtype=np.int64)
        clipped=np.clip(pre,0,qa)
        j=side^(result>>2)
        score+=int((clipped*clipped)@out[phase,j])
        x[j]=np.rint((clipped[:H//2]*clipped[H//2:])*(127.0/(255*255))).astype(np.int64)
    if len(sys.argv)>4:active[i*2:i*2+2]=np.asarray(x)>0
    aux=np.clip((w1[phase]@np.concatenate(x)+bias1[phase])/(127.*512.),0,1)
    second=np.concatenate([aux,aux**2])@w2[phase]+b2[phase]
    residual=np.clip(second,0,1)@w3[phase]
    network=score/(qa*qa*qb)+residual
    pred=1/(1+math.exp(-network))
    truth=1/(1+math.exp(-label/400));game=(result&3)/2
    y[i]=[(pred-truth)**2,(pred-game)**2,(pred-.8*truth-.2*game)**2,network]
dest=Path(sys.argv[2]);dest.write_bytes(sample+y.tobytes())
print(net,'steps',trained,'MSE',y.mean(axis=0)[:3],'sha256',hashlib.sha256(net.read_bytes()).hexdigest())

if len(sys.argv)>4:
    assert source.name=='c97_00.nj' and sys.argv[4].endswith('.hpp')
    from math import sqrt
    def clusters(lo,hi):
        remaining=list(range(lo,hi));groups=[]
        # Maximize neighboring activations in 32-bit words. Greedy grouping
        # affects instruction count only. No value is changed or discarded.
        data=active.T.copy()
        amount=data.sum(1)
        while remaining:
            top=max(remaining,key=lambda i:amount[i])
            remaining.remove(top)
            union=data[top].copy();g=[top]
            for t in range(3):
                r=np.array(remaining)
                joint=np.logical_and(data[r],union).sum(1)
                degree=np.sqrt(amount[r]+1.)
                best=remaining[int(np.argmax((joint+.02)/degree))]
                union|=data[best];g.append(best);remaining.remove(best)
            groups.append((int(union.sum()),g))
        return [i for _,g in sorted(groups,reverse=True) for i in g]
    order=clusters(0,128)+clusters(128,H//2)
    assert sorted(order)==list(range(H//2))
    def density(mask):return float(mask.reshape(-1,4).any(1).mean())
    print('Nonzero four-byte packs, before',density(active),'after',density(active[:,order]))
    text='// Permutation only. Activity sample from training shard c97_00.\n'
    text+='inline constexpr unsigned short permute[H/2]={\n'
    for j in range(0,H//2,16):text+=' '+','.join(map(str,order[j:j+16]))+',\n'
    text+='};\n'
    Path(sys.argv[4]).write_text(text,encoding='ascii')

