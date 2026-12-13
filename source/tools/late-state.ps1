# Read five equally spaced late, unquantized checkpoints from one trainer.
# A shared delete handle permits normal rotation of the published file.
param([Parameter(Mandatory)][string]$Name,[int]$Last=1572864)
$ErrorActionPreference='Stop'
if($Name -notin @('tide','cirrus','lumen','solstice','raptor','canopy')){throw 'Wrong training directory'}
if(($Last%6144) -ne 0){throw 'Choose an aligned run length'}
$src="net/$Name";$dest="net/$Name-late"
New-Item -ItemType Directory -Path $dest -Force|Out-Null
$sync=[IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
function Read-LateValues([string]$file,[int]$wanted,[string]$path){
 if(!(Test-Path -LiteralPath $file)){return 0}
 try{$source=[IO.File]::Open([IO.Path]::GetFullPath($file),[IO.FileMode]::Open,[IO.FileAccess]::Read,$sync)}catch [IO.FileNotFoundException]{return 0}
 try {
  $header=[IO.BinaryReader]::new($source)
  if($header.ReadUInt64() -ne 0x4e4a545241494e31L){throw 'Unexpected checkpoint header'}
  $step=$header.ReadUInt64()
  if($step -eq $wanted){
    $spec=$header.ReadUInt64()
    $total=$header.ReadUInt64()
    $source.Position=32+12*[long]$total
    if($source.Length-$source.Position -lt 48000000 -or $source.Length-$source.Position -gt 230000000){throw 'Invalid layer size'}
    $tmp="$path.writing"
    $save=[IO.File]::Open([IO.Path]::GetFullPath($tmp),[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try{$source.CopyTo($save,1048576);$save.Flush($true)}finally{$save.Dispose()}
    [IO.File]::Move($tmp,$path)
    $hash=(Get-FileHash $path).Hash
    "$step $spec $total $hash" |Set-Content -Encoding ascii -LiteralPath "$path.txt"
  }
  return $step
 }finally{$source.Dispose()}
}
foreach($j in @(4,3,2,1,0)){
 $wanted=$Last-$j*30720
 $savePath=[IO.Path]::GetFullPath("$dest/batch-$wanted.f32")
 if((Test-Path -LiteralPath $savePath) -and (Test-Path -LiteralPath "$savePath.txt")){continue}
 while($true){
   if((Test-Path -LiteralPath net/PAUSE) -or (Test-Path -LiteralPath "$src/STOP")){return}
   $n=Read-LateValues "$src/resume.bin" $wanted $savePath
   if($n -gt $wanted){$n=Read-LateValues "$src/previous.bin" $wanted $savePath}
   if($n -eq $wanted){"$(Get-Date -Format o) $Name $n saved";break}
   if($n -gt $wanted){throw "Missed snapshot $wanted; discard this trial"}
   Start-Sleep -Seconds 4
 }
}
