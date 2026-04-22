from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from typing import Optional
import uvicorn
import os
import sys
from dotenv import load_dotenv

# Add current directory to path so we can import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(BASE_DIR, ".env")
if os.path.isfile(env_path):
    load_dotenv(env_path, override=True)

from classifier import QuestionClassifier

app = FastAPI(title="Multi-Agent System Gateway")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (for development). In production, set to ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Classifier
# We assume the classifier model LLM is running on the configured port
classifier_url = os.getenv("AGENT_CLASSIFIER_URL", "http://localhost:7999")
classifier = QuestionClassifier(classifier_url=classifier_url)

# Register Agents (Must match start_multi_agents.py ports)
math_url = os.getenv("AGENT_MATH_URL", "http://localhost:8000")
classifier.register_agent(
    name="Math-Expert",
    url=math_url,
    domain="mathematics",
    description="Expert in math. Solves equations, calculus, algebra, and number theory problems."
)

physics_url = os.getenv("AGENT_PHYSICS_URL", "http://localhost:8002")
classifier.register_agent(
    name="Physics-Expert",
    url=physics_url,
    domain="physics",
    description="Expert in physics. Explains mechanics, thermodynamics, electromagnetism, and quantum physics."
)

class QuestionRequest(BaseModel):
    question: str
    force_teacher: bool = False
    rejected_agent_response: Optional[str] = None
    original_timestamp: Optional[float] = None

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """
    Main entry point for the Multi-Agent System.
    1. Classifies the question.
    2. Routes to the appropriate specialist agent.
    3. Router falls back to Teacher (local Qwen 30B), then Gemini backup if needed.
    """
    try:
        # Run blocking classifier code in a separate thread pool
        # This keeps the main event loop free to handle other requests
        result = await run_in_threadpool(
            classifier.ask,
            request.question,
            force_teacher=request.force_teacher,
            rejected_agent_response=request.rejected_agent_response,
            original_timestamp=request.original_timestamp
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok", "agents": classifier.get_all_agents()}

if __name__ == "__main__":
    gateway_port = int(os.getenv("GATEWAY_PORT", 10086))
    print(f"Starting Gateway API on port {gateway_port}...")
    uvicorn.run(app, host="0.0.0.0", port=gateway_port)
