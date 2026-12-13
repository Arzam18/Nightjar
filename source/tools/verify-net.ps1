# Verify a network independently with NumPy, portable AVX2 and Zen 4 SIMD.
param([Parameter(Mandatory)][string]$Network,[Parameter(Mandatory)][string]$Tag,
      [string]$ReferencePython='python',[string]$Validation='',[string]$Records='')
$ErrorActionPreference='Stop'
$env:Path='C:\msys64\ucrt64\bin;'+$env:Path
$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1'
$fp=[IO.BinaryReader]::new([IO.File]::OpenRead((Resolve-Path -LiteralPath $Network).ProviderPath))
try{$signature=[Text.Encoding]::ASCII.GetString($fp.ReadBytes(8)).Trim([char]0);$width=$fp.ReadInt32();$buckets=$fp.ReadInt32()}
finally{$fp.Dispose()}
$flags=@('-DNJ_EXTERNAL',"-DNJ_WIDTH=$width","-DNJ_BUCKETS=$buckets")
$checker='qa/reference.py'
if($signature -in @('NJUE02','NJUE03','NJUE04','NJUE05','NJUE06')){$checker='qa/horizon_ref.py';$flags+='-DNJ_HORIZON'}
if($signature -eq 'NJUE03'){$flags+='-DNJ_SWIFT'}
if($signature -eq 'NJUE04'){$flags+='-DNJ_ANGLES'}
if($signature -eq 'NJUE05'){$flags+='-DNJ_XRAY'}
if($signature -eq 'NJUE06'){$flags+=@('-DNJ_ANGLES','-DNJ_XRAY')}
$file="qa/test-$Tag.bin"
& $ReferencePython $checker $Network $file $Records
if($LASTEXITCODE){throw 'NumPy reference failed'}
foreach($arch in @('x86-64-v3','znver4')){
  $test="bin/test-$Tag-$arch.exe"
  & g++.exe -std=c++20 -O3 "-march=$arch" -Isrc -static @flags src/board.cpp src/eval.cpp qa/nettest.cpp -o $test
  if($LASTEXITCODE){throw 'SIMD test build failed'}
  Get-Content qa/eval.fens |& $test $Network $file |Tee-Object -FilePath "logs/verify-$Tag-$arch.txt"|Select-Object -First 2 -Wait
  if($LASTEXITCODE){throw 'SIMD test failed'}
  if($Validation){
    Get-Content qa/eval.fens |& $test $Network $Validation |Tee-Object -FilePath "logs/verify-gpu-$Tag-$arch.txt"|Select-Object -First 2 -Wait
    if($LASTEXITCODE){throw 'CUDA reference check failed'}
  }
}
