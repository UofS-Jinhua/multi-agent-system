# Installation Guide: llama-cpp-python with CUDA Support

## Prerequisites

- **Operating System**: Linux (tested on university server)
- **Python**: 3.11.4 or compatible version
- **NVIDIA Driver**: 580.65.06 or compatible (CUDA 13.0 support)
- **CUDA Toolkit**: CUDA 12.5 (located at `/usr/local/cuda-12.5/`)
- **GPUs**: Multiple NVIDIA GPUs detected (2x L40, 1x RTX A6000)

## Environment Setup

### 1. Verify CUDA Installation

Check that CUDA is available and your GPUs are detected:

```bash
nvidia-smi
```

Verify CUDA toolkit location:

```bash
ls /usr/local/cuda-12.5/
```

### 2. Create Virtual Environment

Navigate to your project directory and create a virtual environment:

```bash
cd /path/to/multi-agent-system  # Use a local disk directory on the server (avoid network home)
python -m venv venv
source venv/bin/activate
```

### 3. Upgrade pip and Build Tools

```bash
pip install --upgrade pip setuptools wheel
```

## Installing llama-cpp-python with CUDA 12.5

### Critical: Set Environment Variables

The key to successful installation is setting proper environment variables for both compilation and linking:

```bash
export PATH=/usr/local/cuda-12.5/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.5/bin/nvcc"
```

**Important Notes:**

- `LD_LIBRARY_PATH` must include system library paths (`/usr/lib/x86_64-linux-gnu` and `/lib/x86_64-linux-gnu`) to resolve linking issues with `libgomp.so.1`, `libcuda.so.1`, and other system libraries
- Without these paths, compilation will succeed but linking will fail

### Install llama-cpp-python

```bash
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125 --no-cache-dir
```

**Expected Output:**

- Download and build from source (~50.7 MB tarball)
- CMake configuration with CUDA support
- Compilation of CUDA kernels and CPU code
- Successful wheel creation (~274 MB)
- Installation of dependencies (numpy, typing-extensions, diskcache, jinja2)

### Installation Time

Expect ~5-10 minutes for compilation depending on server load and CPU performance.

## Install Additional Dependencies

After llama-cpp-python is installed, install the remaining project dependencies:

```bash
pip install fastapi uvicorn pydantic python-multipart requests mysql-connector-python python-dotenv datasets tqdm
```

## Verification

### Check Installation

```bash
pip show llama-cpp-python
```

Expected output should show:

- Name: llama_cpp_python
- Version: 0.3.16 (or newer)
- Location: In your venv site-packages

### Test Import

```bash
python -c "from llama_cpp import Llama; print('llama-cpp-python imported successfully')"
```

## Complete Installation Script

For convenience, here's a complete script to run all steps:

```bash
#!/bin/bash

# Navigate to project directory
cd /path/to/multi-agent-system  # Use a local disk directory on the server (avoid network home)

# Activate virtual environment (create if needed)
if [ ! -d "venv" ]; then
    python -m venv venv
fi
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Set environment variables for CUDA 12.5
export PATH=/usr/local/cuda-12.5/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.5/bin/nvcc"

# Install llama-cpp-python with CUDA support
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125 --no-cache-dir

# Install other dependencies
pip install fastapi uvicorn pydantic python-multipart requests mysql-connector-python python-dotenv datasets tqdm

# Verify installation
python -c "from llama_cpp import Llama; print('Installation successful!')"
```

## Troubleshooting

### Issue: Compilation succeeds but linking fails

**Symptoms:**

```
/usr/local/anaconda3/compiler_compat/ld: warning: libgomp.so.1, needed by bin/libggml-cpu.so, not found
/usr/local/anaconda3/compiler_compat/ld: warning: libcuda.so.1, needed by bin/libggml-cuda.so, not found
```

**Solution:**
Ensure `LD_LIBRARY_PATH` includes system library directories:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

### Issue: CUDA compilation errors with gcc

**Symptoms:**

```
gcc: error: unrecognized command-line option '-compress-mode=size'
```

**Solution:**
This occurs with certain CUDA versions. Try using CUDA 11.8 instead:

```bash
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_COMPILER=/usr/local/cuda-11.8/bin/nvcc"
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu118 --no-cache-dir
```

### Issue: pip tries to build from source instead of using wheels

**Note:** This is expected behavior. The prebuilt wheels from the extra-index-url may not be used if pip determines a source build is needed for your specific environment. The source build with proper environment variables will work correctly.

## Alternative: CUDA 11.8

If CUDA 12.5 causes issues, you can use CUDA 11.8:

```bash
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_COMPILER=/usr/local/cuda-11.8/bin/nvcc"
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu118 --no-cache-dir
```

## Notes

- The installation builds llama-cpp-python from source with CUDA support
- The wheel file is quite large (~274 MB) due to CUDA kernels
- All CUDA architectures are compiled (compute_50 through compute_89)
- The build includes CPU fallback support
- Build time depends on available CPU cores and system load

## Success Indicators

✅ Compilation completes without errors  
✅ Linking succeeds with all libraries found  
✅ Wheel is created and installed  
✅ `pip show llama-cpp-python` shows version 0.3.16+  
✅ Python can import `from llama_cpp import Llama` without errors

---

**Last Updated:** January 29, 2026  
**Tested On:** University Linux server with NVIDIA Driver 580.65.06, Python 3.11.4, CUDA 12.5
