"""Protocol, tactics, time, multithreading, Chess960, reconfiguration, and PV replay."""
import chess,chess.engine,os,random,sys,time,subprocess,threading,queue,pathlib
from pathlib import Path
exe=str(Path(sys.argv[1]).resolve())
from contextlib import closing
engine=chess.engine.SimpleEngine.popen_uci(exe,timeout=12)
print('id',engine.id)
print('options',list(engine.options))
def pv_test(pos,info):
    q=pos.copy(stack=False)
    for m in info.get('pv',[]):
        assert m in q.legal_moves,(pos.fen(),m,q.fen(),info)
        q.push(m)
def test():
    engine.configure({'Hash':16,'Threads':1,'Move Overhead':8})
    b=chess.Board()
    a=engine.analyse(b,chess.engine.Limit(depth=12),multipv=4)
    assert len(a)==4 and len({i['pv'][0] for i in a})==4
    for s in a:pv_test(b,s)
    print('MultiPV',[(x['depth'],x['score'].relative.score(),x['pv'][0].uci()) for x in a])
    result=engine.play(b,chess.engine.Limit(nodes=38000),info=chess.engine.INFO_ALL)
    assert result.move in b.legal_moves
    pv_test(b,result.info)
    print('Nodes test',result.move,result.info.get('nodes'))
    f=chess.Board()
    for m in ['e4','e5','Bc4','Nc6','Qh5','Nf6']:f.push_san(m)
    m=engine.play(f,chess.engine.Limit(mate=2),info=chess.engine.INFO_ALL)
    pv_test(f,m.info);f.push(m.move);assert f.is_checkmate()
    print('Forced mate',m.move,m.info['score'])
    for b in [f,chess.Board('7k/5K2/6Q1/8/8/8/8/8 b - - 0 1')]:
        assert b.is_game_over()
        terminal=engine.play(b,chess.engine.Limit(depth=2)).move
        assert terminal is None or terminal==chess.Move.null(),terminal
    print('Terminal positions OK')
    small=chess.Board('8/8/8/8/2B5/K7/3N4/k7 w - - 0 1')
    forced=engine.play(small,chess.engine.Limit(mate=2),game=object(),info=chess.engine.INFO_ALL)
    pv_test(small,forced.info)
    assert forced.move.uci()=='d2b3' and forced.info['score'].relative.mate()==2,forced
    print('Four-piece mate in two',forced.move,forced.info['score'])
    end=chess.Board('8/4k3/8/8/8/3K4/4R3/8 b - - 0 1')
    if len(sys.argv)>2:
        engine.configure({'SyzygyPath':str(Path(sys.argv[2]).resolve()),'SyzygyProbeLimit':5})
        ans=engine.play(end,chess.engine.Limit(time=.6),info=chess.engine.INFO_ALL)
        assert ans.move in end.legal_moves and ans.info.get('tbhits',0)>0,ans.info
        print('Syzygy',ans.move,ans.info['score'],ans.info['tbhits'])
        engine.configure({'SyzygyPath':'<empty>'})
    rng=random.Random(31824)
    for i in range(72):
        b=chess.Board.from_chess960_pos(rng.randrange(960)) if i%4==1 else chess.Board()
        for j in range(rng.randrange(0,90)):
            if b.is_game_over():break
            b.push(rng.choice(list(b.legal_moves)))
        if b.is_game_over():continue
        res=engine.play(b,chess.engine.Limit(depth=7),info=chess.engine.INFO_ALL)
        assert res.move in b.legal_moves
        pv_test(b,res.info)
        if not all(x in res.info for x in ['pv','score','depth']):raise AssertionError(res.info)
    print('Random legal positions, PV replay OK')
    workers=min(2,engine.options['Threads'].max)
    engine.configure({'Threads':workers,'Clear Hash':None})
    b=chess.Board()
    t0=time.perf_counter()
    with engine.analysis(b) as stream:
        for entry in stream:
            if entry.get('depth',0)>=10:break
        stream.stop()
        assert stream.wait().move in b.legal_moves
    print(workers,'worker(s) + asynchronous stop',round(time.perf_counter()-t0,4))
    result=engine.play(b,chess.engine.Limit(white_clock=1.5,black_clock=1.5,white_inc=.025,black_inc=.025),ponder=True)
    assert result.move in b.legal_moves and result.ponder is not None
    b.push(result.move);b.push(result.ponder)
    result=engine.play(b,chess.engine.Limit(white_clock=1.4,black_clock=1.4,white_inc=.025,black_inc=.025),ponder=True)
    assert result.move in b.legal_moves
    engine.ping()
    print('Ponder hit / isready OK')
    engine.configure({'Threads':1,'Hash':8})
    for t in [.025,.075,.2]:
        t0=time.perf_counter()
        r=engine.play(chess.Board(),chess.engine.Limit(time=t),info=chess.engine.INFO_ALL)
        spent=time.perf_counter()-t0
        assert r.move in chess.Board().legal_moves and spent<t+.08
        print('Fixed ms',round(1000*t),round(1000*spent,2),r.move)
try:
    test()
finally:
    engine.quit()
print('PASS')

