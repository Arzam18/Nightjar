"""Cross-validate legal moves and perft against independent python-chess."""
import subprocess,sys,chess,random,hashlib,time
from pathlib import Path
def command(line):
    proc.stdin.write(line+'\n');proc.stdin.flush()
    ans=proc.stdout.readline().strip()
    if proc.poll() is not None:raise RuntimeError('check failed '+str(proc.returncode))
    return ans
def check(b):
    global total,legal
    line='list '+str(int(b.chess960))+' '+b.shredder_fen(en_passant='fen')
    ans=command(line)
    expected={m.uci() for m in b.legal_moves};found=set(ans.split())
    if expected!=found:raise AssertionError((line, 'missing',expected-found,'extra',found-expected))
    total+=1;legal+=len(found)
def walk(b,d):
    if d==1:return b.legal_moves.count()
    acc=0
    for m in b.legal_moves:
        b.push(m);acc+=walk(b,d-1);b.pop()
    return acc
if __name__=='__main__':
    prog=sys.argv[1] if len(sys.argv)>1 else 'bin/boardtest.exe'
    proc=subprocess.Popen([prog],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    cases=[
       (chess.STARTING_FEN,6,119060324),
       ('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',5,193690690),
       ('8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',6,11030083),
       ('r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1',5,15833292),
       ('rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8',5,89941194),
       ('r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10',4,3894594)]
    total=legal=0;random.seed(1907)
    try:
        for fen,d,n in cases:
            got=command(f'perft {d} {fen}');print(f'perft {d} {got} {fen}',flush=True)
            assert got==str(n),(got,n)
        for n in range(960):
            b=chess.Board.from_chess960_pos(n)
            check(b)
            for s,p in list(b.piece_map().items()):
                if p.piece_type not in [chess.KING,chess.ROOK,chess.PAWN]:b.remove_piece_at(s)
            check(b)
            b.turn=not b.turn;check(b)
        for game in range(260):
            b=chess.Board() if game%2 else chess.Board.from_chess960_pos(random.randrange(960))
            for ply in range(115):
                check(b)
                if b.is_game_over():break
                if ply==37 and game<12:
                    assert int(command('perft 3 '+b.shredder_fen()))==walk(b,3)
                moves=list(b.legal_moves)
                castles=[m for m in moves if b.is_castling(m)]
                b.push(random.choice(castles or moves))
        print('PASS legal sets',total,'children with state roundtrip',legal)
    finally:
        proc.stdin.close();proc.wait()

