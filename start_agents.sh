#!/bin/bash
# Wrapper script to set correct library paths for Linux environments
# This avoids GLIBCXX version conflicts with anaconda

# Set library paths - prioritize system libraries over anaconda
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# Filter out anaconda paths if present
if [[ "$LD_LIBRARY_PATH" == *"anaconda"* ]]; then
    # Remove anaconda lib paths
    NEW_PATH=""
    IFS=':' read -ra PATHS <<< "$LD_LIBRARY_PATH"
    for path in "${PATHS[@]}"; do
        if [[ "$path" != *"anaconda"* ]] && [[ -n "$path" ]]; then
            if [[ -z "$NEW_PATH" ]]; then
                NEW_PATH="$path"
            else
                NEW_PATH="$NEW_PATH:$path"
            fi
        fi
    done
    export LD_LIBRARY_PATH="$NEW_PATH"
fi

# CRITICAL: Preload system's libstdc++.so.6 to override anaconda's old version
# This forces the newer GLIBCXX_3.4.30 to be used
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:$LD_PRELOAD

echo "Using LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "Using LD_PRELOAD: $LD_PRELOAD"
echo ""

# Run the Python script
python start_multi_agents.py "$@"
