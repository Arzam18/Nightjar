"""Check the supplied suite over the UCI port of the actual test executable."""
import hashlib,os,re,json,subprocess,sys,time
from pathlib import Path
suite=Path('challenge/Fable52/perft.epd')
assert hashlib.sha256(suite.read_bytes()).hexdigest()=='d46a649eb0b82b5b152793e606b96bb05d540b5c2cacbf3d633006350d622c66'
engine=Path(sys.argv[1]).resolve()
digest=hashlib.sha256(engine.read_bytes()).hexdigest()
log=Path('logs')/(engine.stem+'-perft.jsonl')
prev={}
if log.exists():
 for line in log.read_text().splitlines():
  a=json.loads(line)
  if a['engine']==digest:prev[(a['case'],a['d'])]=a['got']
def exchange(line,match):
 p.stdin.write(line+'\n');p.stdin.flush()
 while True:
  row=p.stdout.readline()
  if not row:raise ValueError('Unexpected exit')
  if 'rejected' in row.lower():raise ValueError((line,row))
  if row.startswith(match):return row.strip()
p=subprocess.Popen([str(engine)],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=1)
n=total=0
start=time.monotonic()
try:
 exchange('uci','uciok')
 with log.open('a') as fp:
  for i,line in enumerate(suite.read_text().splitlines(),1):
   fen=line.split(';')[0].strip()
   exchange('position fen '+fen+'\nisready','readyok')
   expected=re.findall(r'D(\d+)\s+(\d+)',line)
   assert len(expected)==6
   for depth,count in expected:
    d=int(depth);target=int(count)
    got=prev.get((i,d))
    if got is None:
      got=int(exchange('go perft '+depth,'Nodes searched:').split()[-1])
      fp.write(json.dumps(dict(engine=digest,case=i,d=d,expected=target,got=got))+'\n')
    assert target==got,(i,d,fen,target,got)
    total+=got;n+=1
   fp.flush();os.fsync(fp.fileno())
   if i%20==0:print(i,n,total,flush=True)
 assert n==756
 print('PASS',i,'positions',n,'checks',total,'leaves checked,',round(time.monotonic()-start,1),'seconds',flush=True)
finally:
 p.stdin.write('quit\n');p.stdin.flush();p.wait(timeout=12)

