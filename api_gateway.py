from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
import uvicorn
import os
import sys

# Add current directory to path so we can import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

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
# We assume the classifier model LLM is running on port 7999 (default in start_multi_agents.py)
classifier = QuestionClassifier(classifier_url="http://localhost:7999")

# Register Agents (Must match start_multi_agents.py ports)
classifier.register_agent(
    name="Math-Expert",
    url="http://localhost:8000",
    domain="mathematics",
    description="Expert in math. Solves equations, calculus, algebra, and number theory problems."
)

classifier.register_agent(
    name="Physics-Expert",
    url="http://localhost:8002",
    domain="physics",
    description="Expert in physics. Explains mechanics, thermodynamics, electromagnetism, and quantum physics."
)

class QuestionRequest(BaseModel):
    question: str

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
        result = await run_in_threadpool(classifier.ask, request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok", "agents": classifier.get_all_agents()}

if __name__ == "__main__":
    print("Starting Gateway API on port 8080...")
    uvicorn.run(app, host="0.0.0.0", port=8080)
