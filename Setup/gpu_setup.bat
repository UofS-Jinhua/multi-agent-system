@echo off
echo ============================================
echo  Qwen 3 8b Chat Server - GPU Setup
echo ============================================
echo.
echo Using pre-built CUDA binaries for llama-cpp-python.
echo.


echo.
echo Installing dependencies...
py -m pip install --upgrade pip
py -m pip install fastapi uvicorn pydantic python-multipart requests

echo.
echo Installing llama-cpp-python with pre-built CUDA binaries...
py -m pip uninstall llama-cpp-python -y

echo.
echo Detected CUDA 12.8 - using CUDA 12.5 compatible wheel...
set CMAKE_ARGS=-DGGML_CUDA=on
set FORCE_CMAKE=1
py -m pip install --upgrade --force-reinstall --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125


pause
