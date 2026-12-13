param([string]$model,[string]$prefix)
$ErrorActionPreference='Stop'
$env:Path='C:\msys64\ucrt64\bin;'+$env:Path
$stream=[IO.BinaryReader]::new([IO.File]::OpenRead((Resolve-Path $model).ProviderPath))
try{
 $format=[Text.Encoding]::ASCII.GetString($stream.ReadBytes(8)).Trim([char]0)
 $h=$stream.ReadInt32()
}finally{$stream.Dispose()}
$flags=@("-DNJ_WIDTH=$h")
if($format -in @('NJUE02','NJUE03','NJUE04','NJUE05','NJUE06')){$flags+='-DNJ_HORIZON'}
if($format -eq 'NJUE03'){$flags+='-DNJ_SWIFT'}
if($format -eq 'NJUE04'){$flags+='-DNJ_ANGLES'}
if($format -eq 'NJUE05'){$flags+='-DNJ_XRAY'}
if($format -eq 'NJUE06'){$flags+=@('-DNJ_ANGLES','-DNJ_XRAY')}
$build="bin/hold-$format-$h.exe"
if(!(Test-Path $build)){
 & g++.exe -O3 -std=c++20 -march=znver4 -static -DNJ_EXTERNAL -Isrc @flags src/board.cpp src/eval.cpp qa/holdout.cpp -o $build
 if($LASTEXITCODE){throw "Holdout build failed"}
}
& $build $model|Tee-Object "logs/$prefix-holdout.csv"
if($LASTEXITCODE){throw 'Invalid model or holdout data'}
