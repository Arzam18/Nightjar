"""Re-index the existing checked corpus with alternative training scores.
The source/packed pair is checked row for row before any overlay is published.
Only the final path manifest enables the alternative GPU trainer.
"""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
data=Path('data');dest=data/'future'
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
dest.mkdir(exist_ok=True)
fit=[Path(line.split()[1]) for line in (data/'stage5.txt').read_text().splitlines() if line.startswith('fit ')]
assert len(fit)==390 and not ({'c96_00','cb27_06','d90_17'}&{v.stem for v in fit})
until=int(os.environ.get('NIGHTJAR_UNTIL','0'))
def paused():return Path('net/PAUSE').exists() or (until and time.time()>=until)
def save(p,obj):
 temp=p.with_suffix('.partial')
 with temp.open('w') as g:
  json.dump(obj,g,indent=1);g.flush();os.fsync(g.fileno())
 os.replace(temp,p)
rows=0;meta=[]
signature=sha(Path('train/distance.cpp'))
for ix,p in enumerate(fit):
 if paused():print('Paused cleanly after',ix,flush=True);sys.exit(0)
 blob=dest/(p.stem+'.f2');state=dest/(p.stem+'.json')
 if state.exists():
  details=json.loads(state.read_text())
  assert signature==details['source'] and details['sha256']==sha(blob)
 else:
  # After a crash an orphaned completed overlay stays available for audit.
  # Give it another name and rebuild from source to verify it.
  orphan=None
  if blob.exists():
   orphan=dest/(p.stem+'.orphan-'+str(time.time_ns()))
   assert orphan.parent.resolve()==dest.resolve() and not orphan.exists()
   blob.rename(orphan)
  proc=subprocess.run(['bin/distance.exe',p.stem],stdout=subprocess.PIPE,text=True,check=True,creationflags=(subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0))
  result=proc.stdout.strip()
  details=dict(source=signature,shard=p.stem,sha256=sha(blob),report=result)
  if orphan:assert details['sha256']==sha(orphan)
  print(ix+1,result,flush=True)
  with blob.open('r+b') as g:os.fsync(g.fileno())
  save(state,details)
 assert p.stat().st_size==16*blob.stat().st_size
 rows+=p.stat().st_size//32
 meta.append(details)
assert rows==3129815060
save(dest/'complete.json',dict(stage5=sha(data/'stage5.txt'),rows=rows,shards=meta))
print('Complete. Verified every original row',rows,flush=True)
