from pathlib import Path
import sys,hashlib
hold={'c96_00','cb27_06','d90_17'}
shards=sorted(Path('data/packed').glob('*.nj'))
assert hold.issubset({s.stem for s in shards})
p=Path(sys.argv[1])
lines=[('valid' if s.stem in hold else 'fit')+' '+s.as_posix()+'\n' for s in shards]
text=''.join(lines)
if p.exists():assert p.read_text()==text
else:p.write_text(text)
print(len(shards),'files',sum(s.stat().st_size//32 for s in shards if s.stem not in hold),'training samples')

