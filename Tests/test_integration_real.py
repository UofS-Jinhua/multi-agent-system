import sys
import os
import time
import json
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_base import Database, GeminiClient

def test_integration():
    print("--- Starting Integration Test ---")
    
    # 1. Test JSONL Storage
    print("\n1. Testing JSONL storage...")
    db = Database()
    try:
        test_q = f"Integration Test Question {time.time()}"
        test_a = "Integration Test Answer"
        record = {
            "metadata": {"timestamp": time.time()},
            "input": {"question": test_q, "max_tokens": 32},
            "classification": {"domain": "test", "confidence": 1.0},
            "routing": {"final_agent": "TestAgent", "hops": 0},
            "response": {"answer": test_a, "success": True, "source": "local_agent"},
            "diagnostics": {"from_test": True}
        }
        saved = db.add_record(record)
        if not saved:
            print("❌ JSONL write failed.")
            return

        file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "User_Data", "agent_responses.jsonl")
        if not os.path.exists(file_path):
            print(f"❌ JSONL file missing: {file_path}")
            return

        with open(file_path, "r", encoding="utf-8") as fp:
            lines = [line.strip() for line in fp if line.strip()]
        if not lines:
            print("❌ JSONL file is empty after write.")
            return

        parsed = json.loads(lines[-1])
        if parsed.get("input", {}).get("question") != test_q:
            print("❌ Last record does not match inserted test question.")
            return

        print("✅ JSONL Write Success: Entry added to User_Data/agent_responses.jsonl")
    except Exception as e:
        print(f"❌ JSONL Storage Error: {e}")
        return

    # 2. Test Gemini API
    print("\n2. Testing Gemini API...")
    gemini = GeminiClient()
    if not gemini.api_key:
        print("❌ Skipped: No GOOGLE_API_KEY found in .env")
    else:
        try:
            # Ask a simple question
            response = gemini.ask("What is 2+2? Answer with just the number.")
            if response:
                print(f"✅ Gemini Success: Received answer: '{response}'")
            else:
                print("❌ Gemini Failed: No response received (check logs/console).")
        except Exception as e:
            print(f"❌ Gemini Error: {e}")

if __name__ == "__main__":
    test_integration()
