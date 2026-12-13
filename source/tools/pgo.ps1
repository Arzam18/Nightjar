# Compile a profile-guided engine from the project's own fixed eight-position
# benchmark. The benchmark is used by GCC to choose code layout, not to train the net.
param([Parameter(Mandatory)][string]$Network,
 [Parameter(Mandatory)][string]$Output,
 [ValidateSet('zen4','avx2')][string]$Target="zen4",
 [string]$Version="1.0",[int]$Recipe=0,
 [string[]]$Options=@(),[switch]$Dev)
$ErrorActionPreference='Stop'
$old=Get-Location
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
 $tag='prof-'+[IO.Path]::GetFileNameWithoutExtension($Output)
 if ($tag -notmatch '^[\w.-]+$'){throw 'Use a short output filename'}
 # Keep generated GCC coverage paths below Windows CRT limits even after unzipping.
 $folder='build/p'+[guid]::NewGuid().ToString('N').Substring(0,9)
 New-Item -ItemType Directory -Path $folder |Out-Null
 $temp="$folder/train.exe"
 $base=@{Network=$Network;Output=$temp;Target=$Target;Version=$Version;Recipe=$Recipe;LTO=$true;Development=$Dev}
 $base.Options=@($Options)+@("-fprofile-generate","-fprofile-update=single")
 & .\tools\build.ps1 @base | Out-Host
 if($LASTEXITCODE -ne 0){throw 'PGO instrumented build failed'}
 if($Dev){
   @("setoption name Recipe value 0","bench 13","setoption name Recipe value 40","bench 13","setoption name Recipe value 168","bench 13","setoption name Recipe value 1576","bench 13","setoption name Recipe value 3752","bench 13","setoption name Recipe value 5672","bench 13","setoption name Recipe value 9768","bench 13","setoption name Recipe value 17960","bench 13","quit") |& $temp
 }else{ & $temp bench 13 }
 if($LASTEXITCODE -ne 0){throw 'Benchmark did not finish'}
 if(!(Get-ChildItem -LiteralPath $folder -Filter '*.gcda' -Recurse)){throw 'No compiler profile emitted'}
 $base.Options=@($Options)+@("-fprofile-use","-fprofile-correction","-Werror=missing-profile")
 & .\tools\build.ps1 @base | Out-Host
 if($LASTEXITCODE -ne 0){throw 'PGO build did not consume all expected profiles'}
 & $temp --selftest
 if($LASTEXITCODE -ne 0){throw 'PGO self-test failed'}
 Copy-Item -LiteralPath $temp -Destination $Output
 Get-FileHash -LiteralPath $Output|Format-List Hash,Path
}finally{Set-Location -LiteralPath $old}

