"""
Classifier Accuracy Testing Script
Tests the fine-tuned classifier against the ground truth dataset.
Measures accuracy by comparing predicted domain routing vs expected routing.
"""

import json
import sys
import os
from pathlib import Path
import requests
from typing import Dict, List, Tuple

# Add parent directory to path to import classifier
sys.path.append(str(Path(__file__).parent.parent))

# Configuration
CLASSIFIER_URL = "http://localhost:7999"
DATASET_PATH = "../Datasets/classifier_test.jsonl"  
RESULTS_OUTPUT = "classifier_results_FT.json"

class ClassifierTester:
    def __init__(self, classifier_url: str):
        self.classifier_url = classifier_url
        self.test_results = []
        
    def normalize_domain(self, domain: str) -> str:
        """Normalize domain names to handle common variations"""
        if not domain:
            return ""
        
        domain = domain.lower().strip()
        
        # Mapping of variations to canonical names
        mappings = {
            'math': 'mathematics',
            'maths': 'mathematics',
            'coding': 'programming',
            'code': 'programming',
            'general': 'general'
        }
        
        return mappings.get(domain, domain)
        
    def load_dataset(self, dataset_path: str) -> List[Dict]:
        """Load test dataset from JSONL file"""
        dataset = []
        
        if not os.path.exists(dataset_path):
            print(f"Error: Dataset not found at {dataset_path}")
            print("Please update DATASET_PATH in the script to point to your test data.")
            return dataset
            
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    dataset.append(data)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON at line {line_num}: {e}")
                    
        print(f"Loaded {len(dataset)} samples from dataset")
        return dataset
    
    def extract_ground_truth(self, sample: Dict) -> str:
        """
        Extract the expected domain from the dataset.
        Handles multiple possible formats:
        - 'messages' format: [{"role": "user", ...}, {"role": "assistant", "content": "DOMAIN"}]
        - 'domain' key
        - 'routing_json' key containing JSON with domain
        - 'output' key containing JSON with domain
        """
        # Messages format (standard for classifier training)
        if 'messages' in sample and isinstance(sample['messages'], list):
            for msg in sample['messages']:
                if msg.get('role') == 'assistant':
                    # Assistant content is the domain label
                    domain = msg.get('content', '').strip().lower()
                    if domain:
                        return self.normalize_domain(domain)
        
        # Direct domain field
        if 'domain' in sample:
            return self.normalize_domain(sample['domain'])
        
        # Check routing_json or output fields
        for key in ['routing_json', 'output', 'assistant', 'response']:
            if key in sample:
                try:
                    if isinstance(sample[key], str):
                        routing = json.loads(sample[key])
                    else:
                        routing = sample[key]
                    
                    if 'domain' in routing:
                        return self.normalize_domain(routing['domain'])
                except:
                    continue
        
        return None
    
    def classify_question(self, question: str) -> Tuple[str, float, Dict]:
        """
        Send question DIRECTLY to classifier LLM to get domain prediction.
        This tests ONLY the classifier's domain prediction capability.
        Does NOT use the routing system or AgentRouter.
        Returns: (predicted_domain, confidence, full_response)
        """
        prompt = f"""You are a question classifier. Analyze the question and determine which expert domain it belongs to.

Available expert domains:
- mathematics: Math problems, equations, calculus, algebra, geometry
- physics: Physics problems, mechanics, thermodynamics, electromagnetism
- programming: Coding questions, algorithms, software development
- general: General knowledge, other topics

Question: "{question}"

Determine which domain this question belongs to. Output ONLY valid JSON (reasoning must be under 200 words):

{{
    "domain": "the domain name (mathematics/physics/programming/general)",
    "confidence": 0.95,
    "reasoning": "brief explanation (max 200 words)"
}}"""

        try:
            response = requests.post(
                f"{self.classifier_url}/v1/chat/completions",
                json={
                    "model": "classifier",
                    "messages": [
                        {"role": "system", "content": "You are a question classifier. Output ONLY valid JSON. Do not use thinking tags."},
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": 1024,
                    "temperature": 0.1,
                    "stop": ["</think>", "\n\n\n", "<think>"]
                },
                timeout=30
            )
            
            if response.status_code != 200:
                return None, 0.0, {"error": f"HTTP {response.status_code}"}
            
            result = response.json()
            content = result["choices"][0]["message"]["content"].strip()
            original_content = content  # Save for error reporting
            
            # Clean response - remove thinking tags
            if "<think>" in content:
                think_end = content.find("</think>")
                if think_end != -1:
                    # Complete think block found, remove everything up to and including </think>
                    content = content[think_end + 8:].strip()
                else:
                    # Incomplete think block (truncated response), try to remove from start
                    think_start = content.find("<think>")
                    # Look for JSON start after the <think> tag
                    json_start = content.find("{", think_start)
                    if json_start != -1:
                        content = content[json_start:].strip()
            
            # Extract from code blocks
            if '```json' in content:
                start = content.find('```json') + 7
                end = content.find('```', start)
                if end != -1:
                    content = content[start:end].strip()
            elif '```' in content:
                start = content.find('```') + 3
                end = content.find('```', start)
                if end != -1:
                    content = content[start:end].strip()
            
            # Try to extract JSON object from text
            # Find the first '{' and last '}'
            first_brace = content.find('{')
            last_brace = content.rfind('}')
            
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                content = content[first_brace:last_brace + 1]
            elif first_brace != -1:
                # JSON started but not closed - try to fix it
                content = content[first_brace:]
                # If there's an unterminated string, try to close the JSON
                if content.count('"') % 2 != 0:
                    # Odd number of quotes - string is unterminated
                    content = content.rstrip() + '"}'
                else:
                    content = content.rstrip() + '}'
            
            # Parse JSON
            parsed = json.loads(content)
            domain = self.normalize_domain(parsed.get('domain', ''))
            confidence = float(parsed.get('confidence', 0.0))
            
            return domain, confidence, parsed
            
        except requests.exceptions.Timeout:
            return None, 0.0, {"error": "Request timeout"}
        except requests.exceptions.ConnectionError:
            return None, 0.0, {"error": "Connection failed - is classifier running?"}
        except json.JSONDecodeError as e:
            # Return detailed error with raw content for debugging
            error_msg = f"JSON parse error: {str(e)}"
            return None, 0.0, {
                "error": error_msg, 
                "raw_content": original_content[:500] if 'original_content' in locals() else content[:500],
                "cleaned_content": content[:500] if 'content' in locals() else ""
            }
        except Exception as e:
            return None, 0.0, {"error": str(e), "raw_content": original_content[:500] if 'original_content' in locals() else ""}
    
    def test_dataset(self, dataset: List[Dict]) -> Dict:
        """Test classifier on entire dataset and calculate metrics"""
        correct = 0
        total = 0
        failed = 0
        
        for idx, sample in enumerate(dataset, 1):
            # Extract question - handle messages format first
            question = None
            if 'messages' in sample and isinstance(sample['messages'], list):
                for msg in sample['messages']:
                    if msg.get('role') == 'user':
                        question = msg.get('content', '').strip()
                        break
            
            # Fallback to other formats
            if not question:
                question = sample.get('question') or sample.get('instruction') or sample.get('user')
            
            if not question:
                print(f"Sample {idx}: No question found, skipping")
                continue
            
            # Extract ground truth
            ground_truth = self.extract_ground_truth(sample)
            if not ground_truth:
                print(f"Sample {idx}: No ground truth domain found, skipping")
                continue
            
            # Get prediction
            predicted, confidence, full_response = self.classify_question(question)
            
            if predicted is None:
                failed += 1
                error_detail = full_response.get('error', 'Unknown error')
                
                # Show more details for JSON errors
                if 'JSON parse error' in error_detail:
                    print(f"Sample {idx}/{len(dataset)}: FAILED - {error_detail}")
                    if 'raw_content' in full_response:
                        print(f"  Raw output: {full_response['raw_content'][:200]}...")
                    if 'cleaned_content' in full_response:
                        print(f"  Cleaned: {full_response['cleaned_content'][:200]}...")
                else:
                    print(f"Sample {idx}/{len(dataset)}: FAILED - {error_detail}")
                
                self.test_results.append({
                    "sample_id": idx,
                    "question": question[:100] + "..." if len(question) > 100 else question,
                    "ground_truth": ground_truth,
                    "predicted": None,
                    "confidence": 0.0,
                    "correct": False,
                    "error": full_response.get('error'),
                    "raw_output": full_response.get('raw_content', '')[:500]
                })
                continue
            
            # Check if correct
            is_correct = (predicted == ground_truth)
            total += 1
            if is_correct:
                correct += 1
            
            status = "✓" if is_correct else "✗"
            print(f"Sample {idx}/{len(dataset)}: {status} GT: {ground_truth} | Pred: {predicted} (conf: {confidence:.2f})")
            
            self.test_results.append({
                "sample_id": idx,
                "question": question[:100] + "..." if len(question) > 100 else question,
                "ground_truth": ground_truth,
                "predicted": predicted,
                "confidence": confidence,
                "correct": is_correct,
                "full_response": full_response
            })
        
        # Calculate metrics
        accuracy = (correct / total * 100) if total > 0 else 0.0
        
        metrics = {
            "total_samples": len(dataset),
            "tested": total,
            "failed": failed,
            "correct": correct,
            "incorrect": total - correct,
            "accuracy": accuracy
        }
        
        return metrics
    
    def save_results(self, metrics: Dict, output_path: str):
        """Save detailed test results to JSON file"""
        output = {
            "metrics": metrics,
            "detailed_results": self.test_results
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"\nDetailed results saved to: {output_path}")
    
    def print_summary(self, metrics: Dict):
        """Print test summary"""
        print("\n" + "="*60)
        print("CLASSIFIER ACCURACY TEST RESULTS")
        print("="*60)
        print(f"Total Samples:    {metrics['total_samples']}")
        print(f"Successfully Tested: {metrics['tested']}")
        print(f"Failed/Errors:    {metrics['failed']}")
        print(f"Correct:          {metrics['correct']}")
        print(f"Incorrect:        {metrics['incorrect']}")
        print(f"\n{'ACCURACY:':<20} {metrics['accuracy']:.2f}%")
        print("="*60)

def main():
    print("Starting Classifier Accuracy Test...")
    print(f"Classifier URL: {CLASSIFIER_URL}")
    print(f"Dataset Path: {DATASET_PATH}\n")
    
    # Check if classifier is running
    try:
        response = requests.get(f"{CLASSIFIER_URL}/health", timeout=5)
    except:
        print("ERROR: Classifier server is not running!")
        print(f"Please start the classifier on {CLASSIFIER_URL}")
        print("Run: python start_multi_agents.py")
        return
    
    # Initialize tester
    tester = ClassifierTester(CLASSIFIER_URL)
    
    # Load dataset
    dataset = tester.load_dataset(DATASET_PATH)
    if not dataset:
        print("ERROR: No data to test. Exiting.")
        return
    
    # Run tests
    print(f"\nTesting classifier on {len(dataset)} samples...\n")
    metrics = tester.test_dataset(dataset)
    
    # Print summary
    tester.print_summary(metrics)
    
    # Save results
    tester.save_results(metrics, RESULTS_OUTPUT)

if __name__ == "__main__":
    main()
