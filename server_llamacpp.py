"""
Multi-Agent LLM Server using llama-cpp-python
Serves Qwen 8B model with OpenAI-compatible API
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, AsyncGenerator
from contextlib import asynccontextmanager
import uvicorn
from llama_cpp import Llama
import json
import time
import argparse
import os

app = FastAPI(title="Multi-Agent LLM Server")

# Global model instance and config
llm = None
MODEL_PATH = None
SYSTEM_PROMPT = None  # Default system prompt for this agent
N_CTX = 4096
N_GPU_LAYERS = -1
N_BATCH = 256
N_THREADS = 8

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 40

class CompletionRequest(BaseModel):
    model: str
    prompt: str
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 40




async def lifespan(app: FastAPI):
    global llm 
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    
    print("=" * 50)
    print("Loading model...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Prompt format: Qwen ChatML")
    print("This may take 2-5 minutes for large models...")
    print("=" * 50)
    
    try:
        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,             # Context window size
            n_gpu_layers=N_GPU_LAYERS,  # -1 = offload all layers to GPU
            n_batch=N_BATCH,         # Batch size for prompt processing
            n_threads=N_THREADS,     # Number of CPU threads (if needed)
            verbose=False,            # Not Show loading progress
            use_mlock=False,         # Disable for large models (prevents OOM)
            use_mmap=True,           # Use memory mapping
        )
        print("[OK] Model loaded successfully!")
        print(f"[OK] Context size: {llm.n_ctx} tokens")
        print("[OK] GPU layers: All layers offloaded to GPU")
        print("=" * 50)
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        print("Please check the model path and ensure the GGUF file exists.")
        raise

    yield  # Control is yielded to the application here

    print("Shutting down and freeing resources...")
    llm = None

app = FastAPI(title="Multi-Agent LLM Server", lifespan=lifespan)

@app.get("/")
async def root():
    return {
        "message": "Multi-Agent LLM Server",
        "model_path": MODEL_PATH,
        "prompt_format": "qwen",
        "system_prompt": SYSTEM_PROMPT,
        "model_loaded": llm is not None,
        "endpoints": ["/v1/chat/completions", "/v1/completions", "/v1/models"]
    }

@app.get("/v1/models")
async def list_models():
    model_name = os.path.basename(MODEL_PATH).replace(".gguf", "")
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "owned_by": "user",
                "created": int(time.time())
            }
        ]
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if llm is not None else "model_not_loaded",
        "model_loaded": llm is not None
    }

def format_messages_to_prompt(messages: List[Message]) -> str:
    """Format messages to Qwen's ChatML format"""
    prompt = ""
    
    # Qwen ChatML format
    for msg in messages:
        if msg.role == "system":
            prompt += f"<|im_start|>system\n{msg.content}<|im_end|>\n"
        elif msg.role == "user":
            prompt += f"<|im_start|>user\n{msg.content}<|im_end|>\n"
        elif msg.role == "assistant":
            prompt += f"<|im_start|>assistant\n{msg.content}<|im_end|>\n"
    
    prompt += "<|im_start|>assistant\n"
    return prompt

@app.post("/v1/completions")
async def create_completion(request: CompletionRequest):
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        if request.stream:
            return StreamingResponse(
                stream_completion(request),
                media_type="text/event-stream"
            )
        
        # Non-streaming completion
        output = llm(
            request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            echo=False
        )
        
        return {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "text": output["choices"][0]["text"],
                    "index": 0,
                    "finish_reason": output["choices"][0]["finish_reason"]
                }
            ],
            "usage": {
                "prompt_tokens": output["usage"]["prompt_tokens"],
                "completion_tokens": output["usage"]["completion_tokens"],
                "total_tokens": output["usage"]["total_tokens"]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def stream_completion(request: CompletionRequest) -> AsyncGenerator[str, None]:
    """Stream completion responses"""
    for chunk in llm(
        request.prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stream=True
    ):
        data = {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "text": chunk["choices"][0]["text"],
                    "index": 0,
                    "finish_reason": chunk["choices"][0].get("finish_reason")
                }
            ]
        }
        yield f"data: {json.dumps(data)}\n\n"
    
    yield "data: [DONE]\n\n"

@app.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest):
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Inject system prompt if configured and not already present
        messages = request.messages.copy()
        if SYSTEM_PROMPT:
            has_system = any(msg.role == "system" for msg in messages)
            if not has_system:
                # Prepend default system prompt
                messages.insert(0, Message(role="system", content=SYSTEM_PROMPT))
        
        # Format messages to prompt format
        prompt = format_messages_to_prompt(messages)
        
        if request.stream:
            return StreamingResponse(
                stream_chat_completion(request, prompt),
                media_type="text/event-stream"
            )
        
        # Non-streaming chat completion
        output = llm(
            prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            echo=False,
            stop=["<|im_end|>"]  # Stop token for Qwen
        )
        
        content = output["choices"][0]["text"].strip()
        
        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content
                    },
                    "finish_reason": output["choices"][0]["finish_reason"]
                }
            ],
            "usage": {
                "prompt_tokens": output["usage"]["prompt_tokens"],
                "completion_tokens": output["usage"]["completion_tokens"],
                "total_tokens": output["usage"]["total_tokens"]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def stream_chat_completion(request: ChatCompletionRequest, prompt: str) -> AsyncGenerator[str, None]:
    """Stream chat completion responses"""
    for chunk in llm(
        prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stream=True,
        stop=["<|im_end|>"]
    ):
        text = chunk["choices"][0]["text"]
        
        data = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": chunk["choices"][0].get("finish_reason")
                }
            ]
        }
        yield f"data: {json.dumps(data)}\n\n"
    
    yield "data: [DONE]\n\n"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent LLM Server")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the GGUF model file"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on (default: 8000)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Default system prompt for this agent (optional)"
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=4096,
        help="Context window size (default: 4096)"
    )
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="Number of layers to offload to GPU (default: -1 for all)"
    )
    parser.add_argument(
        "--n-batch",
        type=int,
        default=256,
        help="Batch size for prompt processing (default: 256)"
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=8,
        help="Number of CPU threads (default: 8)"
    )
    
    args = parser.parse_args()
    
    # Set global config
    MODEL_PATH = args.model
    SYSTEM_PROMPT = args.system_prompt
    N_CTX = args.n_ctx
    N_GPU_LAYERS = args.n_gpu_layers
    N_BATCH = args.n_batch
    N_THREADS = args.n_threads
    
    print("\n" + "=" * 50)
    print("Starting Multi-Agent LLM Server")
    print("Using llama-cpp-python with GPU acceleration")
    print(f"Model: {MODEL_PATH}")
    print(f"Port: {args.port}")
    print(f"Prompt Format: Qwen ChatML")
    print(f"n_ctx: {N_CTX}")
    print(f"n_batch: {N_BATCH}")
    print(f"n_gpu_layers: {N_GPU_LAYERS}")
    print(f"n_threads: {N_THREADS}")
    if SYSTEM_PROMPT:
        print(f"System Prompt: {SYSTEM_PROMPT[:60]}..." if len(SYSTEM_PROMPT) > 60 else f"System Prompt: {SYSTEM_PROMPT}")
    print("=" * 50 + "\n")
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info"
    )