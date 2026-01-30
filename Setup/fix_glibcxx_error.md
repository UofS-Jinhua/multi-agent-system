# Fix: GLIBCXX_3.4.30 Not Found Error

## Problem

When running llama-cpp-python with CUDA on a Linux server that has Anaconda installed, you may encounter:

```
OSError: /usr/local/anaconda3/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found
RuntimeError: Failed to load shared library 'libllama.so'
```

## Root Cause

- The virtual environment uses Anaconda's Python interpreter
- Anaconda's `libstdc++.so.6` only has GLIBCXX up to version 3.4.26
- llama-cpp-python compiled with CUDA requires GLIBCXX_3.4.30
- System's `libstdc++.so.6` has GLIBCXX_3.4.30, but Anaconda's version is loaded first

## Solution

Use `LD_PRELOAD` to force the system's newer `libstdc++.so.6` to load before Anaconda's old version.

### Option 1: Use the Wrapper Script (Recommended)

Run the multi-agent system using the provided wrapper script:

```bash
./start_agents.sh
```

The script automatically sets:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:$LD_PRELOAD
```

### Option 2: Set Environment Variables Manually

Before running any Python scripts that use llama-cpp-python:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
python your_script.py
```

### Option 3: Add to Virtual Environment Activation

Automatically set the environment when activating the venv:

```bash
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH' >> venv/bin/activate
echo 'export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:$LD_PRELOAD' >> venv/bin/activate
```

Then deactivate and reactivate:

```bash
deactivate
source venv/bin/activate
```

## Verification

Check which libstdc++ version is being used:

```bash
strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep GLIBCXX | tail -5
```

Should show GLIBCXX_3.4.30 (or higher) at the end.

Check if your venv uses Anaconda's Python:

```bash
readlink -f venv/bin/python
```

If it shows `/usr/local/anaconda3/bin/python`, you need the LD_PRELOAD fix.

## Why LD_PRELOAD Works

`LD_PRELOAD` tells the dynamic linker to load specific libraries **before** any others, even those in the Python binary's RPATH. This overrides Anaconda's bundled libstdc++.so.6 with the system's newer version.

## Notes

- This fix is Linux-specific and kept in the `linux` git branch
- Windows doesn't have this issue
- The wrapper script automatically filters out Anaconda paths from LD_LIBRARY_PATH
- No need to reinstall llama-cpp-python - the compiled binaries work fine with the correct library

---

**Related Files:**

- [start_agents.sh](../start_agents.sh) - Wrapper script with environment fixes
- [install_llama_cpp_cuda.md](install_llama_cpp_cuda.md) - Installation guide
