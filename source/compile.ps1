param([ValidateSet('zen4','avx2')][string]$Target='zen4',[switch]$Parallel)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Path bin,build,logs -Force|Out-Null
$flags=@('-DNJ_EVALCACHE','-DNJ_LOOKAHEAD','-DNJ_CHALLENGE','-DNJ_GROUPS','-DNJ_SPARSE','-DNJ_FUSED','-DNJ_QUARTET','-DNJ_LOCKS','-DNJ_COMPASS')
$version='1.0 Falcon Classic'
$file='bin/Nightjar-Falcon-'+$Target+'.exe'
if($Parallel){
 $flags+='-DNJ_PARALLEL'
 $version='1.0 Falcon Parallel'
 $file='bin/Nightjar-Falcon-Parallel-'+$Target+'.exe'
}
& ./tools/pgo.ps1 -Network net/selected.nnue -Output $file -Target $Target -Version $version -Options $flags -Recipe 3752
if($LASTEXITCODE){throw 'Compilation failed'}
& $file --selftest
if($LASTEXITCODE){throw 'Self-test failed'}
& $file bench 14
if($LASTEXITCODE){throw 'Benchmark failed'}
