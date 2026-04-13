from llama_cpp import Llama
import sys
try:
    print("Attempting to load model on GPU...")
    llm = Llama(model_path="./models/Qwen3-4B-Q4_K_M.gguf", n_gpu_layers=-1, n_ctx=512)
    print("Model loaded successfully!")
    sys.exit(0)
except Exception as e:
    print("Error:", e)
    sys.exit(1)
