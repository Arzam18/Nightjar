"""Checksum source shards and prepare the exact records for each training stage.
Run from the project directory. Only new files are written by the packer.
"""
import argparse,hashlib,json,subprocess,os,re,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=argparse.ArgumentParser()
p.add_argument('stage',type=int,choices=range(1,6))
p.add_argument('--packers',type=int,choices=range(1,5),default=2)
p.add_argument('--verify',action='store_true')
args=p.parse_args()
root=Path('data')
pack=root/'packed'
manifest=root/('stage%d.txt'%args.stage)
hold={'c96_00','cb27_06','d90_17'}
plan=Path('train/fetch.ps1').read_text(encoding='utf-8-sig')
meta={}
sources={}
for i in range(1,args.stage+1):
 line=re.search(r'^\s*'+str(i)+r'=@\(([^)]+)\)',plan,re.M)
 assert line
 for spec in re.findall(r"'([^']+)'",line[1]):
  name,low,high=spec.split(':')
  if name not in meta:
   meta[name]={p['path'].split('/')[-1]:p for p in json.loads((root/(name+'-meta.json')).read_text(encoding='utf-8-sig'))}
  for j in range(int(low),int(high)+1):
   stem=f'{name}_{j:02d}'
   assert stem not in sources
   sources[stem]=meta[name][stem+'.vf']
assert hold.issubset(sources)
print('checking',len(sources),'source shards',flush=True)
records={}
for stem,info in sorted(sources.items()):
 vf=root/(stem+'.vf')
 if vf.stat().st_size!=info['size']:raise ValueError(f'{vf} size mismatch')
 with vf.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!=info['lfs']['oid']:raise ValueError(f'{vf} checksum mismatch')
 records[stem]={'sha256':h,'bytes':vf.stat().st_size}
print('SHA-256 passed',sum(v['bytes'] for v in records.values()),'source bytes',flush=True)
def process(stem):
 dst=pack/(stem+'.nj')
 if not dst.exists():
  if args.verify:raise ValueError(f'{dst} missing')
  r=subprocess.run(['bin/pack.exe',str(root/(stem+'.vf'))],text=True,stdout=subprocess.PIPE,check=True)
  text=r.stdout.strip()
  num=int(re.search(r'samples=(\d+)',text)[1])
  if num*32!=dst.stat().st_size:raise ValueError(f'{stem} inconsistent count')
  with dst.open('r+b') as f:os.fsync(f.fileno())
 else:text=''
 if dst.stat().st_size%32!=0 or dst.stat().st_size<32*262144:raise ValueError(f'{stem} malformed records')
 records[stem]['rows']=dst.stat().st_size//32
 return text
with ThreadPoolExecutor(max_workers=args.packers) as team:
 for k,line in enumerate(team.map(process,records)):
  if line:print(line,flush=True)
expected=''.join(('valid' if stem in hold else 'fit')+' data/packed/'+stem+'.nj\n' for stem in records)
if manifest.exists():assert manifest.read_text()==expected
else:
 tmp=manifest.with_suffix('.tmp')
 with tmp.open('w') as fp:fp.write(expected);fp.flush();os.fsync(fp.fileno())
 os.replace(tmp,manifest)
out=Path('logs')/('source-stage%d.json'%args.stage)
with out.open('w') as f:json.dump(records,f,indent=1);f.flush();os.fsync(f.fileno())
rows=sum(v['rows'] for k,v in records.items() if k not in hold)
sweep=sum(v['rows']//65536*65536 for k,v in records.items() if k not in hold)
print('ready',manifest,rows,'fit rows',sweep,'used per 16384-batch sweep',len(hold),'reserved files')

