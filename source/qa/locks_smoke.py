"""Verify a compiled Nightjar program using independently generated positions.
Syzygy is only queried by the Python observer. An engine is given no table path.
"""
from collections import Counter
from pathlib import Path
import chess,chess.engine,chess.syzygy,random,sys,hashlib,json,time
exe=Path(sys.argv[1]).resolve(strict=True)
draws=Counter()
def score(b):
 if b.is_checkmate():return -1
 if b.is_stalemate()or b.is_insufficient_material()or b.halfmove_clock>=100:return 0
 x=tb.probe_wdl(b)
 if abs(x)!=2:return 0
 if b.halfmove_clock>0:
  left=b.halfmove_clock+abs(tb.probe_dtz(b))
  if 99<=left<=101 and b.halfmove_clock!=99:return None
  if b.halfmove_clock==99:
   if x<0:return 0
   for m in b.legal_moves:
    zero=b.is_zeroing(m);b.push(m)
    good=b.is_checkmate()or (zero and tb.probe_wdl(b)==-2)
    b.pop()
    if good:return 1
   return 0
  if left>100:return 0
 return 1 if x>0 else -1
rng=random.Random(110551)
with chess.syzygy.open_tablebase(sys.argv[2])as tb:
 bot=chess.engine.SimpleEngine.popen_uci(str(exe),timeout=16)
 try:
  bot.configure({'Threads':1,'Hash':16})
  for pc in (chess.KNIGHT,chess.BISHOP,chess.ROOK,chess.QUEEN):
   for col in (chess.WHITE,chess.BLACK):
    for file in range(8):
     for rank in range(1,6):
      p=file+rank*8
      for side in (True,False):
       for tick in (0,0,53,89,99):
        while True:
         b=chess.Board(None);b.turn=side;b.halfmove_clock=tick
         b.set_piece_at(p,chess.Piece(chess.PAWN,True));b.set_piece_at(p+8,chess.Piece(chess.PAWN,False))
         for square,token in zip(rng.sample([s for s in range(64)if s not in (p,p+8)],3),[(chess.KING,True),(chess.KING,False),(pc,col)]):
          b.set_piece_at(square,chess.Piece(*token))
         if not b.is_valid()or b.is_game_over():continue
         target=score(b)
         if target is not None:break
        response=bot.play(b,chess.engine.Limit(time=.01),info=chess.engine.INFO_ALL)
        assert response.move in b.legal_moves and response.info['depth']==1 and response.info['nodes']==b.legal_moves.count(),(b.fen(),response)
        draws['positions']+=1;draws['halfmove_99']+=int(tick==99)
        b.push(response.move);after=score(b);b.pop()
        if after is None:draws['boundary_uncertain']+=1;continue
        assert -after==target,(b.fen(),response.move,target,-after)
        cp=response.info['score'].pov(side).score(mate_score=31000)
        assert (cp>0)-(cp<0)==target,(b.fen(),cp,target)
        draws['compared']+=1;draws[('loss','draw','win')[target+1]]+=1
 finally:bot.quit()
assert draws['positions']==3200 and draws['compared']>3020
print(json.dumps(dict(sha256=hashlib.file_digest(exe.open('rb'),'sha256').hexdigest(),**draws)))
