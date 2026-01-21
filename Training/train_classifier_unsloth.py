# from unsloth import FastLanguageModel
# import torch
# from datasets import load_dataset
# from trl import SFTTrainer
# from transformers import TrainingArguments
# import json

# # --- Configuration ---

# MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507" 
# MAX_SEQ_LENGTH = 2048
# DTYPE = None # None = auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
# LOAD_IN_4BIT = True # Use 4bit quantization to reduce memory usage

# DATA_PATH = "../router_train_v1.jsonl"
# OUTPUT_DIR = "all_checkpoints"

# def formatting_prompts_func(examples):
#     """
#     Format the dataset for the classifier.
#     Expects input JSONL to have 'user' (question) and 'assistant' (JSON routing) keys
#     or standard messages format.
#     """
#     instructions = []
#     inputs = []
#     outputs = []
    
#     # Check structure of first item to determine parsing strategy
#     # This is a generic mapper for the custom JSONL
    
#     SYSTEM_PROMPT = """You are a question classifier. Output ONLY valid JSON."""

#     for i in range(len(examples["text"])):
#         # Assuming the dataset loads 'text' column if raw, or we process raw content
#         # For simplicity, if your JSONL is just line-by-line objects, we read them differently.
#         # This function depends on how load_dataset reads your specific JSONL.
#         pass
        
#     # Better approach for custom JSONL:
#     # We will format the text column directly in the loading phase or assume 
#     # the JSONL has 'messages' field or 'instruction'/'output' fields.
    
#     # Returning original for now, usually you map this to specific chat template
#     return examples

# def train():
#     print(f"Loading {MODEL_NAME} with Unsloth...")
#     model, tokenizer = FastLanguageModel.from_pretrained(
#         model_name = MODEL_NAME,
#         max_seq_length = MAX_SEQ_LENGTH,
#         dtype = DTYPE,
#         load_in_4bit = LOAD_IN_4BIT,
#     )

#     # 1. Add LoRA adapters
#     model = FastLanguageModel.get_peft_model(
#         model,
#         r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
#         target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
#                           "gate_proj", "up_proj", "down_proj",],
#         lora_alpha = 16,
#         lora_dropout = 0, # Supports any, but = 0 is optimized
#         bias = "none",    # Supports any, but = "none" is optimized
#         use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
#         random_state = 3407,
#         use_rslora = False,  # We support rank stabilized LoRA
#         loftq_config = None, # And LoftQ
#     )

#     # 2. Load Dataset
#     # We simply read the JSONL and format it into a text field compliant with ChatML
#     # Format: <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...
    
#     dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    
#     def format_to_chatml(row):
#         # Adapt this based on your actual router_train_v1.jsonl keys
#         # Assuming keys: "question" -> "routing_json"
        
#         system = "You are a question classifier. Output ONLY valid JSON."
#         user = row.get('question', '') or row.get('instruction', '')
#         assistant = row.get('routing_json', '') or row.get('output', '') or row.get('response', '')
        
#         # Manually constructing ChatML (Qwen supports this natively)
#         text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>"
#         return { "text" : text }

#     dataset = dataset.map(format_to_chatml)

#     # 3. Training
#     trainer = SFTTrainer(
#         model = model,
#         tokenizer = tokenizer,
#         train_dataset = dataset,
#         dataset_text_field = "text",
#         max_seq_length = MAX_SEQ_LENGTH,
#         dataset_num_proc = 2,
#         packing = False, # Can make training 5x faster for short sequences
#         args = TrainingArguments(
#             per_device_train_batch_size = 2,
#             gradient_accumulation_steps = 4,
#             warmup_steps = 5,
#             max_steps = 60, # Adjust based on data size
#             learning_rate = 2e-4,
#             fp16 = not torch.cuda.is_bf16_supported(),
#             bf16 = torch.cuda.is_bf16_supported(),
#             logging_steps = 1,
#             optim = "adamw_8bit",
#             weight_decay = 0.01,
#             lr_scheduler_type = "linear",
#             seed = 3407,
#             output_dir = OUTPUT_DIR,
#         ),
#     )

#     print("Starting training...")
#     trainer.train()

#     # 4. Export to GGUF
#     print("Saving to GGUF...")
#     # This will save the model in GGUF format directly (q8_0 and f16 usually)
#     model.save_pretrained_gguf("classifier_model_gguf", tokenizer, quantization_method = "q4_k_m")
#     print("Done! Model saved to 'classifier_model_gguf'")

# if __name__ == "__main__":
#     train()
