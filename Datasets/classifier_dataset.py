import json
import random
from datasets import load_dataset
from tqdm import tqdm

# Configuration: How many examples per category?
# Keep this balanced so the router doesn't favor one agent.
SAMPLES_PER_CLASS = 2000 

output_data = []

# --- 1. Process MATH (Source: GSM8K) ---
print("Processing Math (GSM8K)...")
ds_math = load_dataset("gsm8k", "main", split="train")
# GSM8K has a 'question' column
count = 0
for row in tqdm(ds_math):
    if count >= SAMPLES_PER_CLASS: break
    
    output_data.append({
        "messages": [
            {"role": "user", "content": row['question']},
            {"role": "assistant", "content": "MATH"}
        ]
    })
    count += 1

# --- 2. Process PHYSICS (Source: Camel-AI Physics) ---
print("Processing Physics (Camel-AI)...")
ds_physics = load_dataset("camel-ai/physics", split="train")
# Camel has 'message_1' as the user question
count = 0
for row in tqdm(ds_physics):
    if count >= SAMPLES_PER_CLASS: break
    
    output_data.append({
        "messages": [
            {"role": "user", "content": row['message_1']},
            {"role": "assistant", "content": "PHYSICS"}
        ]
    })
    count += 1

# --- 3. Process GENERAL/CHAT (Source: Alpaca) ---
# Critical: If you don't have this, saying "Hi" might route to Physics.
print("Processing General (Alpaca)...")
ds_general = load_dataset("tatsu-lab/alpaca", split="train")
count = 0
for row in tqdm(ds_general):
    if count >= SAMPLES_PER_CLASS: break
    
    # We only want simple instructions, not math/science ones
    # A simple filter to avoid polluting 'General' with math questions
    q = row['instruction']
    if any(x in q.lower() for x in ['math', 'calculate', 'physics', 'velocity']):
        continue

    output_data.append({
        "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "GENERAL"}
        ]
    })
    count += 1

# --- 4. Shuffle and Save ---
random.shuffle(output_data)

print(f"Total examples: {len(output_data)}")
with open("router_train_v1.jsonl", "w") as f:
    for entry in output_data:
        f.write(json.dumps(entry) + "\n")

print("Saved to router_train_v1.jsonl")