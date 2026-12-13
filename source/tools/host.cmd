@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl.exe /nologo /MT /O2 /std:c++20 /EHsc /utf-8 /DNOMINMAX /I"%CUDA_PATH%\include" /Fo:build\ %* /link /LIBPATH:"%CUDA_PATH%\lib\x64" cuda.lib nvrtc.lib
exit /b %ERRORLEVEL%

