import sys
import os
import time
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_base import Database, GeminiClient

def test_integration():
    print("--- Starting Integration Test ---")
    
    # 1. Test MySQL Connection
    print("\n1. Testing MySQL Connection...")
    db = Database()
    try:
        # Try to insert a test record
        test_q = f"Integration Test Question {time.time()}"
        test_a = "Integration Test Answer"
        db.add_entry(test_q, test_a, source="test_script")
        print("✅ MySQL Write Success: Entry added to 'qa_pairs' table.")
    except Exception as e:
        print(f"❌ MySQL Error: {e}")
        return

    # 2. Test Gemini API
    print("\n2. Testing Gemini 3 Pro API...")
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
