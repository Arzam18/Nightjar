# Fetch only pinned, checksum-validated CC BY 4.0 data shards. Run from the project root.
param([ValidateSet(1,2,3,4,5)][int]$Stage=1)
$ErrorActionPreference="Stop"
$ProgressPreference="SilentlyContinue"
$rev='6c3a702d5ac202a37027193b91b7f4ab76f09a3c'
$base='https://huggingface.co/datasets/adamtwiss/incipit-data'
$sets=@{
  1=@('c97:0:11','cb27:0:6','d90:0:17','c62B:0:2','c96:0:0')
  2=@('c97:12:31','cb27:7:18','d90:18:31','c96:1:7','c71:0:4')
  3=@('c96:8:31','cb27:19:31','d89:0:31','c95:0:15','c62B:3:5')
  4=@('c95:16:31','d88:0:31','cb26:0:24','c94:0:25','c71:5:12')
  5=@('c93:0:31','cb25:0:21','d87:0:31','c94:26:31','cb26:25:31')
}
New-Item -Type Directory -Force -Path data,logs|Out-Null
foreach($s in $sets[$Stage]) {
 $set,$lo,$hi=$s.Split(':')
 $meta="data/$set-meta.json"
 if(!(Test-Path -LiteralPath $meta)){
   Invoke-RestMethod -Uri "https://huggingface.co/api/datasets/adamtwiss/incipit-data/tree/$rev/cal2/$set" -TimeoutSec 30|ConvertTo-Json -Depth 7 -Compress|Set-Content -Encoding utf8 $meta
 }
 $list=Get-Content -LiteralPath $meta -Raw|ConvertFrom-Json
 for($i=[int]$lo;$i -le [int]$hi;$i++){
  $file=$set+'_'+$i.ToString('00')+'.vf'
  $m=$list|Where-Object path -eq "cal2/$set/$file"
  if(!$m.lfs.oid){throw "No checksum available for $file"}
  $dest="data/$file"
  if((Test-Path -LiteralPath $dest) -and (Get-FileHash -LiteralPath $dest).Hash -eq $m.lfs.oid){continue}
  for($j=1;$j -le 4;$j++){
   try{
     Invoke-WebRequest -UseBasicParsing -Uri "$base/resolve/$rev/cal2/$set/$file" -OutFile "$dest.part" -TimeoutSec 165
     $stream=[IO.File]::Open((Resolve-Path -LiteralPath "$dest.part").ProviderPath,[IO.FileMode]::Open,[IO.FileAccess]::ReadWrite,[IO.FileShare]::Read)
     try{$stream.Flush($true)}finally{$stream.Dispose()}
     $hash=(Get-FileHash -LiteralPath "$dest.part").Hash
     if($hash -ne $m.lfs.oid){throw "checksum mismatch for $file"}
     Move-Item -LiteralPath "$dest.part" -Destination $dest -Force
     "$(Get-Date -Format o) $file $($m.size) $hash"|Tee-Object -FilePath "logs/fetch-$Stage.txt" -Append
     break
   }catch{if($j -eq 4){throw};Start-Sleep -Seconds (3*$j)}
  }
 }
}
