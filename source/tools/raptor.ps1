# Continue from Nightjar's own completed vesper run, never the weights of an opponent.
param([switch]$Pilot,[switch]$NewNightjarParent)
$ErrorActionPreference='Stop'
$env:NIGHTJAR_UNTIL='0'
if((Test-Path net/PAUSE)){throw 'Paused or closed'}
$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
$parent='net/vesper/resume.bin'
if(!$NewNightjarParent -and (Get-FileHash -LiteralPath $parent).Hash -ne '816C7A790F5B5C04C6AE291D831E204C850B9D1BEBF3140CC30CFB004E34F2E1'){throw 'Original Nightjar parent checkpoint changed'}
if(!(Test-Path 'data/future/complete.json')){throw 'Missing labels'}
if(!(Test-Path 'bin/grow-trainer.exe')){
 & ./tools/host.cmd train/wings.cpp /DNJ_HORIZON /DNJ_ANGLES /DNJ_XRAY /DNJ_DISTANCE /DNJ_EXTEND /Fe:bin/grow-trainer.exe
 if($LASTEXITCODE){throw 'Network expansion host failed'}
}
$tag=if($Pilot){'raptor-smoke'}else{'raptor'}
$steps=if($Pilot){2048}else{786432}
if(Test-Path "net/$tag/STOP"){throw 'Training paused'}
& ./bin/grow-trainer.exe "net/$tag" data/stage5.txt 1024 $steps 16384 1.0 16 950791 0.000265 0.158 $parent 302741 1572864 | Tee-Object -FilePath "logs/$tag.log" -Append |Select-Object -Last 2
if($LASTEXITCODE){throw 'Continuation training failed'}
