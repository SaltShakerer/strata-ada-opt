if "%STRATA_ROOT%"=="" set "STRATA_ROOT=%USERPROFILE%\Documents\Strata"
if "%VS2022_ROOT%"=="" set "VS2022_ROOT=C:\Program Files\Microsoft Visual Studio\2022\Community"
@echo off
call "%VS2022_ROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%VS2022_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS2022_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_INK_CUDA_ARCHS=89 -DSTRATA_BUILD_TESTS=OFF -S "%STRATA_ROOT%\benchmarks\strata-src\engine\src\inkling2" -B "%STRATA_ROOT%\benchmarks\strata-build"
if errorlevel 1 exit /b %errorlevel%
cmake --build "%STRATA_ROOT%\benchmarks\strata-build" --target strata-inkling -j 12
