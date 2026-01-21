import os
import subprocess
import sys

# --- Configuration ---
# Path to your GGUF model
# Note: Training requires a base model that supports gradient checkpointing, results with quantized GGUF vary.
# Usually, for llama.cpp training, a non-quantized GGUF (f16 or f32) is preferred, but Q8_0 might work.
MODEL_PATH = "../models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf" 

# Path to your training data
DATA_PATH = "../router_train_v1.jsonl"

# Path to the llama.cpp 'finetune' binary
# Assuming you have compiled llama.cpp and 'finetune.exe' (Windows) or 'finetune' (Linux) is available.
# Set this to the absolute path of your executable.
LLAMA_CPP_TRAIN_BIN = "C:/path/to/llama.cpp/build/bin/Release/llama-finetune.exe"

# Output files
OUTPUT_CHECKPOINT = "classifier_lora.gguf"

# Training Hyperparameters
CTX_LEN = 1024
LORA_R = 16
LORA_ALPHA = 16
EPOCHS = 3
BATCH_SIZE = 1

def convert_jsonl_to_text(jsonl_path, text_path):
    """
    Converts the JSONL dataset into a plain text format compatible with llama.cpp training.
    Format: The script usually expects raw text. We will format it as a Chat completion.
    """
    import json
    
    SYSTEM_PROMPT = """You are a question classifier. Output ONLY valid JSON."""
    
    with open(jsonl_path, 'r', encoding='utf-8') as fin, open(text_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            try:
                data = json.loads(line)
                # Format:
                # <|im_start|>system
                # ...<|im_end|>
                # <|im_start|>user
                # Question...<|im_end|>
                # <|im_start|>assistant
                # JSON...<|im_end|>
                
                text = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                text += f"<|im_start|>user\nQuestion: \"{data['question']}\"<|im_end|>\n"
                text += f"<|im_start|>assistant\n{data['classification']}<|im_end|>\n"
                
                fout.write(text)
            except Exception as e:
                print(f"Skipping line due to error: {e}")

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    if not os.path.exists(LLAMA_CPP_TRAIN_BIN):
        print(f"Error: llama-finetune binary not found at {LLAMA_CPP_TRAIN_BIN}")
        print("Please point 'LLAMA_CPP_TRAIN_BIN' to your llama.cpp finetune executable.")
        return

    # 1. Prepare Data
    training_text_file = "training_data.txt"
    if not os.path.exists(DATA_PATH):
         print(f"Warning: {DATA_PATH} not found. Creating dummy data.")
         import json
         with open(DATA_PATH, "w") as f:
            dummy_data = {
                "question": "What is 2+2?",
                "classification": "{\"domain\": \"mathematics\", \"confidence\": 1.0}"
            }
            f.write(json.dumps(dummy_data) + "\n")
            
    print("Converting JSONL to Qwen Chat format for llama.cpp...")
    convert_jsonl_to_text(DATA_PATH, training_text_file)

    # 2. Construct Command
    # Documentation: https://github.com/ggerganov/llama.cpp/tree/master/examples/finetune
    cmd = [
        LLAMA_CPP_TRAIN_BIN,
        "--model-base", MODEL_PATH,
        "--train-data", training_text_file,
        "--lora-out", OUTPUT_CHECKPOINT,
        "--ctx", str(CTX_LEN),
        "--rope-freq-base", "10000", # Adjust based on model
        "--rope-freq-scale", "1.0",
        "--adam-iter", "30", # Steps per checkpoint
        "--epochs", str(EPOCHS),
        "--batch", str(BATCH_SIZE),
        "--lora-r", str(LORA_R),
        "--lora-alpha", str(LORA_ALPHA),
        "--use-checkpointing", # Gradient checkpointing to save VRAM
        "--use-flash", # Flash Attention if supported
    ]

    print("\nRunning command:")
    print(" ".join(cmd))
    
    # 3. Execute
    try:
        subprocess.run(cmd, check=True)
        print(f"\nTraining complete! Adapter saved to {OUTPUT_CHECKPOINT}")
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with error code {e.returncode}")
    except FileNotFoundError:
        print("\nFailed to run executable. Check the path.")

if __name__ == "__main__":
    main()
