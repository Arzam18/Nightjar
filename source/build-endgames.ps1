# Reconstruct the four-piece data from the bundled three-piece tables.
# Use a clean directory of generated tables for an independent reproduction.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:Path='C:\msys64\ucrt64\bin;'+$env:Path
New-Item -ItemType Directory -Force bin,build,net/four|Out-Null
foreach($mode in 'quartet','quartet_pack'){
 & g++.exe -std=c++20 -O3 -march=x86-64-v3 -static -Isrc "train/$mode.cpp" src/board.cpp train/threes.s -o "bin/$mode.exe"
 if($LASTEXITCODE){throw 'Cannot compile endgame tool'}
}
& ./bin/quartet.exe
if($LASTEXITCODE){throw 'Retrograde analysis did not complete'}
& ./bin/quartet_pack.exe build/reconstructed.bin
if($LASTEXITCODE){throw 'Packing failed'}
if((Get-FileHash build/reconstructed.bin).Hash -ne (Get-FileHash net/Quartet.bin).Hash){throw 'Data differs'}
Write-Output 'All endings reconstructed exactly.'

& g++.exe -std=c++20 -O3 -march=x86-64-v3 -static -Isrc train/locks.cpp src/board.cpp -o bin/locks.exe
if($LASTEXITCODE){throw 'Cannot compile the locked-pawn generator'}
if(!(Test-Path -LiteralPath build/locks-reconstructed.bin)){
 & ./bin/locks.exe build/reconstructed.bin build/locks-reconstructed.bin
 if($LASTEXITCODE){throw 'Generation failed'}
}
if((Get-FileHash build/locks-reconstructed.bin).Hash -ne (Get-FileHash net/Locks.bin).Hash){throw 'Locked-pawn data differs'}
Write-Output 'Locked-pawn endings match.'
