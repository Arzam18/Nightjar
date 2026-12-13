param(
 [string]$Network="net/selected.nnue",
 [string]$Output="bin/nightjar.exe",
 [ValidateSet("avx2","zen4","native")][string]$Target="zen4",
 [int]$Width=0,[int]$Buckets=0,[string]$Version='1.0',[int]$Recipe=0,
 [switch]$Development,[switch]$LTO,[switch]$DebugChecks,
 [string[]]$Options=@()
)
$ErrorActionPreference="Stop"
$old=Get-Location
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try{
 $gcc='C:\msys64\ucrt64\bin\gcc.exe'
 $gxx='C:\msys64\ucrt64\bin\g++.exe'
 $env:Path='C:\msys64\ucrt64\bin;'+$env:Path
 New-Item -ItemType Directory -Force -Path build,bin|Out-Null
 $isa=@{zen4='znver4';avx2='x86-64-v3';native='native'}[$Target]
 $flags=@("-march=$isa",'-O3','-Isrc','-fno-math-errno','-ffp-contract=fast')
 if(!$DebugChecks){$flags+='-DNDEBUG'}
 if($LTO){$flags+='-flto=2'}
 $stamp=[System.IO.Path]::GetFileNameWithoutExtension($Output)
 $nn=(Resolve-Path -LiteralPath $Network).ProviderPath.Replace('\','/')
 $inputFile=[IO.BinaryReader]::new([IO.File]::OpenRead($nn))
 try{
  $signature=[Text.Encoding]::ASCII.GetString($inputFile.ReadBytes(8)).Trim([char]0)
  $realWidth=$inputFile.ReadInt32()
  $realBuckets=$inputFile.ReadInt32()
 }finally{$inputFile.Dispose()}
 if($Width -eq 0){$Width=$realWidth}
 if($Buckets -eq 0){$Buckets=$realBuckets}
 if($Width -ne $realWidth -or $Buckets -ne $realBuckets -or ($signature -notin @('NJUE01','NJUE02','NJUE03','NJUE04','NJUE05','NJUE06'))){throw 'Network does not match target'}
 if($Version -notmatch '^[a-zA-Z0-9 ._-]+$'){throw 'Invalid version'}
 ('#define NJ_VERSION "'+$Version+'"')|Set-Content -LiteralPath "build/$stamp-tag.hpp" -Encoding ascii
 $pawn=(Resolve-Path -LiteralPath 'net/kpk.bin').ProviderPath.Replace('\','/')
 $major=(Resolve-Path -LiteralPath 'net/major.bin').ProviderPath.Replace('\','/')
 if($nn.Contains('"')){throw "Invalid network path"}
 $asm=@"
.section .rdata,"dr"
.balign 64
.global nightjar_weights
.global nightjar_end
nightjar_weights:
.incbin "$nn"
nightjar_end:
.balign 64
.global nj_pawn_ending
nj_pawn_ending:
.incbin "$pawn"
.global nj_major_ending
nj_major_ending:
.incbin "$major"
"@
 if($Options -contains '-DNJ_QUARTET'){
  $quartet=(Resolve-Path -LiteralPath 'net/Quartet.bin').ProviderPath.Replace('\','/')
  if((Get-FileHash -LiteralPath $quartet).Hash -ne '0E73549F7C14D5AAE0F526A7BE5E16D2E0A50ED7E242E9FBF71CBB49B1B66BD8'){throw 'Built-in four-piece data failed verification'}
  $asm+=[Environment]::NewLine
  $asm+=@"
.balign 64
.global nj_quartet
.global nj_quartet_end
nj_quartet:
.incbin "$quartet"
nj_quartet_end:
"@
 }
 if($Options -contains '-DNJ_LOCKS'){
   $locks=(Resolve-Path -LiteralPath 'net/Locks.bin').ProviderPath.Replace('\','/')
   if((Get-FileHash -LiteralPath $locks).Hash -ne 'D541190F484250FD54768A08C91CA995A04620EADAD78116705C5650E02BC880'){throw 'Incorrect locked-pawn data'}
   $asm+=[Environment]::NewLine
   $asm+=@"
.balign 64
.global nj_locks
.global nj_locks_end
nj_locks:
.incbin "$locks"
nj_locks_end:
"@
 }
 $asm|Set-Content -LiteralPath "build/$stamp.s" -Encoding ascii
 $external=@()
 & 'C:\msys64\ucrt64\bin\windres.exe' --input tools/nightjar.rc --output "build/$stamp-res.o" --output-format=coff
 if($LASTEXITCODE){throw 'Windows metadata build failed'}
 $defs=@("-DNJ_WIDTH=$Width","-DNJ_BUCKETS=$Buckets","-DNJ_RECIPE=$Recipe",'-include',"build/$stamp-tag.hpp")
 if($signature -in @('NJUE02','NJUE03','NJUE04','NJUE05','NJUE06')){$defs+='-DNJ_HORIZON'}
 if($signature -eq 'NJUE03'){$defs+='-DNJ_SWIFT'}
 if($signature -eq 'NJUE04'){$defs+='-DNJ_ANGLES'}
 if($signature -eq 'NJUE05'){$defs+='-DNJ_XRAY'}
 if($signature -eq 'NJUE06'){$defs+=@('-DNJ_ANGLES','-DNJ_XRAY')}
 if($Development){$defs+='-DNJ_EXPERIMENT'}
 & $gxx @flags @defs @Options -std=c++20 -static -s '-Wl,--stack,16777216' src/board.cpp src/eval.cpp src/platform.cpp src/search.cpp src/uci.cpp @external "build/$stamp-res.o" "build/$stamp.s" -o $Output
 if($LASTEXITCODE){throw "Build failed"}
 Get-Item $Output | Select-Object Name,Length,LastWriteTime
}finally{Set-Location -LiteralPath $old}

