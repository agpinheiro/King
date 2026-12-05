@echo off
rem Builds golden.exe against the existing llama.cpp build (does not touch it).
rem Run with:  set PATH=E:\DEV\turboquant\llama.cpp\build\bin\Release;%PATH%   and then golden.exe
setlocal
set LCPP=E:\DEV\turboquant\llama.cpp
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d %~dp0
cl /nologo /std:c++17 /O2 /EHsc /MD /W3 /wd4996 /utf-8 /I%LCPP%\include /I%LCPP%\ggml\include golden.cpp ^
   /Fe:golden.exe /link /LIBPATH:%LCPP%\build\src\Release /LIBPATH:%LCPP%\build\ggml\src\Release llama.lib ggml.lib ggml-base.lib || exit /b 1
echo built %~dp0golden.exe
