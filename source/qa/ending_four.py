"""Probe an actual UCI build, using an independent Python reader and
independent legal moves. The engine has no external tablebase option in use.
"""
import chess,chess.engine,chess.syzygy,random,sys,collections,hashlib,json
from pathlib import Path
exe=Path(sys.argv[1]).resolve(strict=True)
path=Path(sys.argv[2]).resolve(strict=True)
games=int(sys.argv[3]) if len(sys.argv)>3 else 80
rng=random.Random(379241)
def positions(a,b,split):
 while True:
  g=chess.Board(None)
  color=bool(rng.getrandbits(1))
  for sq,p,c in zip(rng.sample(range(64),4),(6,6,a,b),(True,False,color,color^split)):
   g.set_piece_at(sq,chess.Piece(p,c))
  g.turn=bool(rng.getrandbits(1))
  if g.is_valid() and any(g.legal_moves):yield g
def epboards():
 for rank in [4,5]:
  for x in range(8):
   for y in (x-1,x+1):
    if not 0<=y<8:continue
    for rep in range(3):
     while True:
      g=chess.Board(None);g.turn=rank==5
      g.set_piece_at(chess.square(x,rank-1),chess.Piece(chess.PAWN,g.turn))
      g.set_piece_at(chess.square(y,rank-1),chess.Piece(chess.PAWN,not g.turn))
      for k,sq in enumerate(rng.sample([s for s in range(64) if not g.piece_at(s)],2)):
       g.set_piece_at(sq,chess.Piece(6,bool(k)))
      g.ep_square=chess.square(y,rank if g.turn else rank-2)
      if g.is_valid() and g.has_legal_en_passant():break
     yield g
def sign(x):return int(x>0)-int(x<0)
def truth(g):
 if g.is_checkmate():return -1
 if g.is_stalemate() or g.is_insufficient_material() or g.halfmove_clock>=100:return 0
 v=tb.probe_wdl(g)
 return sign(v) if abs(v)==2 else 0
def play(b):
 result=engine.play(b,chess.engine.Limit(white_clock=30.,black_clock=30.,white_inc=.4,black_inc=.4),info=chess.engine.INFO_SCORE)
 assert result.move in b.legal_moves
 s=result.info.get('score')
 assert s is not None, (b.fen(),result)
 return result.move,sign(s.relative.score(mate_score=31000))
starts=collections.Counter();classes={};lines=0;moves=0
with chess.engine.SimpleEngine.popen_uci(str(exe),timeout=30) as engine,chess.syzygy.open_tablebase(str(path)) as tb:
 engine.configure({'Threads':1,'Hash':16})
 def verify(g,follow=False):
  global moves,lines
  expected=truth(g)
  original=g.fen();starts[expected]+=1
  for j in range(180):
   if g.is_checkmate():break
   assert not g.is_game_over(claim_draw=True) or expected==0,(g.fen(),original)
   m,score=play(g);before=g.fen()
   assert score==expected,(before,m,score,expected)
   g.push(m);moves+=1
   assert -truth(g)==expected,(original,before,m,expected,g.fen())
   if not follow or not expected or chess.popcount(g.occupied)<4:return
   expected=-expected
  assert g.is_checkmate(),(original,g.fen())
 for split in [False,True]:
  for a in range(1,6):
   for b in range(a,6):
    stream=positions(a,b,split);won=0
    for i in range(games):
     g=next(stream)
     follow=won<4 and truth(g)!=0
     if follow:won+=1;lines+=1
     verify(g,follow)
    classes[f'{int(split)}:{a}:{b}']=won
  print('split armies',split,'tested',sum(starts.values()),'moves',moves,flush=True)
 g=chess.Board('7k/8/8/8/8/2N5/1B6/K7 w - - 0 1')
 for u in 'b2a3 h8g8 a3b2 g8h8 b2a3 h8g8 a3b2'.split():g.push_uci(u)
 assert g.can_claim_threefold_repetition() and truth(g)==-1
 m,v=play(g);assert m.uci()=='g8h8' and v==0,(m,v)
 g.push(m);assert g.is_repetition(3)
 ep=0
 for g in epboards():verify(g);ep+=1
 # Exact distance and claim boundary at 99 halfmoves. Winning quiet mate,
 # an impossible-to-convert minor-piece mate, and available pawn pushes.
 for fen in ['7k/5K2/8/8/8/8/4N3/5Q2 w - - 99 75','7k/8/8/8/8/1B6/3N4/K7 w - - 99 60','8/8/1k6/4P3/2K5/8/7p/8 w - - 99 85']:
  g=chess.Board(fen);assert g.is_valid()
  def result_after(m):
   x=g.copy();x.push(m)
   return -truth(x)
  scores={m:result_after(m) for m in g.legal_moves}
  m,v=play(g)
  assert v==max(scores.values())==scores[m],(g.fen(),m,v,scores)
 print(json.dumps(dict(sha=hashlib.file_digest(exe.open('rb'),'sha256').hexdigest(),material_classes=len(classes),positions=sum(starts.values()),outcomes=starts,continued_to_conversion=lines,total_plies=moves,ep_tests=ep,halfmove99=3,history_test=1)),flush=True)
