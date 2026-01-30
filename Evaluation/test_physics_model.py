"""
Physics Model Evaluation Script
Tests the physics model against physics_test.jsonl dataset
Stores all model responses for detailed analysis

Note: Physics questions are typically logic-based or open-ended,
unlike math questions which have specific numerical answers.
This script focuses on collecting full model responses for
qualitative analysis rather than exact answer matching.
"""

import json
import requests
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

class PhysicsModelEvaluator:
    def __init__(self, 
                 model_url: str = "http://localhost:8002",
                 test_file: str = "../Datasets/physics_test.jsonl",
                 output_file: str = "physics_model_results.json"):
        self.model_url = model_url
        self.test_file = test_file
        self.output_file = output_file
        self.results = []
        
    def load_test_data(self) -> List[Dict]:
        """Load test dataset from JSONL file"""
        test_data = []
        with open(self.test_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    test_data.append(json.loads(line))
        print(f"Loaded {len(test_data)} test samples from {self.test_file}")
        return test_data
    
    def call_model(self, question: str, max_retries: int = 3) -> Dict:
        """Call the physics model API"""
        endpoint = f"{self.model_url}/v1/chat/completions"
        
        payload = {
            "model": "physics_model",
            "messages": [
                {"role": "user", "content": question}
            ],
            "temperature": 0.1,
            "max_tokens": 8192,
            "stream": False
        }
        
        for attempt in range(max_retries):
            try:
                response = requests.post(endpoint, json=payload, timeout=60)
                response.raise_for_status()
                data = response.json()
                
                # Extract response text
                if "choices" in data and len(data["choices"]) > 0:
                    model_response = data["choices"][0]["message"]["content"]
                    return {
                        "success": True,
                        "response": model_response,
                        "error": None
                    }
                else:
                    return {
                        "success": False,
                        "response": None,
                        "error": "No choices in response"
                    }
                    
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    print(f"  Retry {attempt + 1}/{max_retries} after error: {str(e)}")
                    time.sleep(2)
                else:
                    return {
                        "success": False,
                        "response": None,
                        "error": str(e)
                    }
        
        return {
            "success": False,
            "response": None,
            "error": "Max retries exceeded"
        }
    
    def evaluate(self):
        """Run evaluation on test dataset"""
        print("\n" + "="*60)
        print("Physics Model Evaluation")
        print("="*60)
        print(f"Model URL: {self.model_url}")
        print(f"Test file: {self.test_file}")
        print(f"Output file: {self.output_file}")
        
        # Load test data
        test_data = self.load_test_data()
        
        # Check if server is running
        try:
            response = requests.get(f"{self.model_url}/health", timeout=5)
            print(f"✓ Server is running")
        except:
            print(f"✗ Error: Server not responding at {self.model_url}")
            print(f"  Make sure to start the physics model server first:")
            print(f"  python server_llamacpp.py --model ./models/physics_model_q4_k_m.gguf --port 8002")
            return
        
        # Evaluate each sample
        print(f"\nEvaluating {len(test_data)} samples...")
        successful = 0
        failed = 0
        
        start_time = time.time()
        
        for idx, sample in enumerate(tqdm(test_data, desc="Testing")):
            # Extract question and expected answer
            messages = sample.get("messages", [])
            question = None
            expected_answer = None
            
            for msg in messages:
                if msg["role"] == "user":
                    question = msg["content"]
                elif msg["role"] == "assistant":
                    expected_answer = msg["content"]
            
            if not question:
                print(f"  Warning: Sample {idx} has no user question, skipping")
                continue
            
            # Call model
            result = self.call_model(question)
            
            # Store result
            sample_result = {
                "sample_id": idx,
                "question": question,
                "expected_answer": expected_answer,
                "model_response": result["response"],
                "success": result["success"],
                "error": result["error"],
                "timestamp": datetime.now().isoformat()
            }
            
            self.results.append(sample_result)
            
            if result["success"]:
                successful += 1
            else:
                failed += 1
                print(f"\n  Failed sample {idx}: {result['error']}")
        
        elapsed_time = time.time() - start_time
        
        # Save results
        self.save_results()
        
        # Print summary
        print("\n" + "="*60)
        print("Evaluation Complete")
        print("="*60)
        print(f"Total samples: {len(test_data)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Success rate: {successful/len(test_data)*100:.2f}%")
        print(f"Time elapsed: {elapsed_time:.2f}s")
        print(f"Avg time per sample: {elapsed_time/len(test_data):.2f}s")
        print(f"\nResults saved to: {self.output_file}")
    
    def save_results(self):
        """Save results to JSON file"""
        output_data = {
            "model": "physics_model_q4_k_m.gguf",
            "test_file": self.test_file,
            "total_samples": len(self.results),
            "successful": sum(1 for r in self.results if r["success"]),
            "failed": sum(1 for r in self.results if not r["success"]),
            "timestamp": datetime.now().isoformat(),
            "results": self.results
        }
        
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

def main():
    # Configuration
    MODEL_URL = "http://localhost:8002"  # Physics model port
    TEST_FILE = "../Datasets/physics_test.jsonl"
    OUTPUT_FILE = "physics_model_results_ft.json"
    
    evaluator = PhysicsModelEvaluator(
        model_url=MODEL_URL,
        test_file=TEST_FILE,
        output_file=OUTPUT_FILE
    )
    
    evaluator.evaluate()

if __name__ == "__main__":
    main()
