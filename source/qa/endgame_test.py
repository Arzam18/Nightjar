"""Play out exact fundamental endings using only Nightjar's embedded data."""
from pathlib import Path
import random,sys,chess,chess.engine,collections
random.seed(33573)
dtz=Path('net/kpk.bin').read_bytes()
dtm=Path('net/major.bin').read_bytes()
def classify(b):
    oth=b.occupied & ~b.kings
    if oth==0 or b.is_insufficient_material():return (None,0)
    i=chess.lsb(oth)
    pc=b.piece_at(i)
    wk,bk=b.king(pc.color),b.king(not pc.color)
    turn=int(b.turn!=pc.color)
    if pc.piece_type==1:
        flip=(0 if pc.color else 56) ^ (7 if i&4 else 0)
        wk^=flip;bk^=flip;i^=flip
        idx=wk+64*bk+4096*turn+8192*(((i>>3)-1)*4+(i&7))
        val=dtz[idx]
    else:
        idx=wk+64*bk+4096*i+turn*262144+int(pc.piece_type==5)*524288
        val=dtm[idx]
    if val==255 or b.halfmove_clock+val>100:return None,0
    return pc.color,val
played=plies=0
with chess.engine.SimpleEngine.popen_uci(str(Path(sys.argv[1]).resolve())) as engine:
    engine.configure({'Threads':1,'Hash':8})
    for p in [1,4,5]:
        for k in range(25):
            while True:
                b=chess.Board(None)
                a,c,d=random.sample(range(64),3)
                b.set_piece_at(a,chess.Piece(6,True));b.set_piece_at(c,chess.Piece(6,False))
                b.set_piece_at(d,chess.Piece(p,bool(k&1)))
                b.turn=random.choice([True,False])
                if b.is_valid() and not b.is_game_over() and classify(b)[0]!=None:break
            expected=classify(b)[0]
            for i in range(124):
                if b.is_game_over():break
                m=engine.play(b,chess.engine.Limit(depth=2)).move
                assert m in b.legal_moves
                old=classify(b)
                b.push(m)
                new=classify(b)
                assert new[0]==expected,(b.fen(),m,old,new)
                if b.halfmove_clock:assert new[1]<old[1],(b.fen(),m,old,new)
                plies+=1
            assert b.is_checkmate() and b.outcome().winner==expected,b.fen()
            played+=1
print('PASS',played,'games reaching checkmate,',plies,'plies; all winning conversions preserved.')
