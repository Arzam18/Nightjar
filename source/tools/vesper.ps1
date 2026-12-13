# A speed/accuracy alternative to Halo using the same expanded corpus.
# Keep the original Horizon feature dimensions and use less game-result noise.
$ErrorActionPreference='Stop'
$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
if(!(Test-Path 'data/stage5.txt')){throw 'Prepare stage 5 before training'}
if(!(Test-Path 'bin/vesper-trainer.exe')){
 & .\tools\host.cmd train/wings.cpp /DNJ_HORIZON /Fe:bin/vesper-trainer.exe
 if($LASTEXITCODE){throw 'CUDA trainer compilation failed'}
}
if(Test-Path -LiteralPath 'net/vesper/STOP'){throw 'Paused before launch'}
& .\bin\vesper-trainer.exe net/vesper data/stage5.txt 1024 1572864 16384 1.0 16 302741 0.00094 0.16 |Tee-Object logs/vesper.log -Append|Select-Object -Last 2
if($LASTEXITCODE){throw 'Vesper training failed'}

