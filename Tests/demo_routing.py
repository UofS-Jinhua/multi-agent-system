"""
Demo: Multi-Agent System with Smart Routing
Shows how agents automatically route questions to the right expert
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_router import AgentRouter
import time

def print_section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")

def demo_routing():
    # Initialize router
    router = AgentRouter()
    
    # Register your agents (update ports based on your setup)
    router.register_agent(
        name="Math-Expert",
        url="http://localhost:8000",
        domain="mathematics",
        description="Expert in mathematics, algebra, calculus, statistics"
    )

    
    router.register_agent(
        name="Physics-Expert",
        url="http://localhost:8002",
        domain="physics",
        description="Expert in physics and physical sciences"
    )
    
    print_section("Multi-Agent System with Smart Routing")
    
    print("Registered Agents:")
    for agent in router.get_all_agents():
        print(f"  [{agent['name']}]")
        print(f"    Domain: {agent['domain']}")
        print(f"    URL: {agent['url']}")
        print()
    
    # Test cases
    test_cases = [
        {
            "question": "Solve the equation: 3x + 7 = 22",
            "start_agent": "http://localhost:8000",
            "expected_domain": "mathematics"
        },
        {
            "question": "What is Newton's second law of motion?",
            "start_agent": "http://localhost:8000",  # Start with math expert
            "expected_domain": "physics"
        },
        {
            "question": "Calculate the derivative of x^2 + 3x",
            "start_agent": "http://localhost:8000",  # Start with math expert
            "expected_domain": "mathematics"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print_section(f"Test Case {i}")
        
        print(f"Question: {test['question']}")
        print(f"Starting Agent: {test['start_agent']}")
        print(f"Expected Domain: {test['expected_domain']}")
        print("\nProcessing...")
        
        result = router.ask_with_routing(
            question=test['question'],
            initial_agent_url=test['start_agent'],
            max_tokens=1024
        )
        
        if result['success']:
            print("\n--- Routing Path ---")
            for entry in result['routing']['routing_history']:
                agent_name = router._get_agent_by_url(entry['agent_url'])
                agent_name = agent_name.name if agent_name else "Unknown"
                
                print(f"\nHop {entry['hop']}: {agent_name}")
                print(f"  Is my domain: {entry['classification']['is_my_domain']}")
                print(f"  Suggested: {entry['classification']['suggested_domain']}")
                print(f"  Confidence: {entry['classification'].get('confidence', 'N/A')}")
                if entry['classification'].get('reasoning'):
                    print(f"  Reasoning: {entry['classification']['reasoning']}")
            
            print(f"\n--- Final Result ---")
            print(f"Final Agent: {result['routing']['final_agent']}")
            print(f"Total Hops: {result['routing']['hops']}")
            print(f"\nAnswer:")
            print(f"  {result['answer'][:300]}...")  # First 300 chars
            
        else:
            print(f"\n[ERROR] {result.get('error', 'Unknown error')}")
        
        time.sleep(1)  # Brief pause between tests

def demo_classification_only():
    """Demo: Just show classification without full routing"""
    router = AgentRouter()
    
    router.register_agent(
        name="Math-Expert",
        url="http://localhost:8000",
        domain="mathematics",
        description="Expert in mathematics"
    )
    
    print_section("Classification Demo")
    
    questions = [
        "What is the square root of 144?",
        "Explain quantum entanglement",
        "Write a hello world program in Python",
        "What is the area of a circle with radius 5?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        classification = router.classify_question(question, "http://localhost:8000")
        
        print(f"  Is Math domain: {classification.get('is_my_domain', 'Unknown')}")
        print(f"  Suggested domain: {classification.get('suggested_domain', 'Unknown')}")
        print(f"  Confidence: {classification.get('confidence', 'N/A')}")
        if classification.get('reasoning'):
            print(f"  Reasoning: {classification['reasoning']}")

if __name__ == "__main__":
    import sys
    
    print("""
╔══════════════════════════════════════════════════════════════════╗
║          Multi-Agent System with Smart Routing - Demo           ║
║                                                                  ║
║  Agents automatically detect if questions belong to their       ║
║  domain and route them to the appropriate expert.               ║
╚══════════════════════════════════════════════════════════════════╝
    """)
    
    print("Make sure your agents are running!")
    print("Start them with: python start_multi_agents.py")
    print()
    
    input("Press Enter to start demo...")
    
    try:
        # Run full routing demo
        demo_routing()
        
        # Optionally run classification-only demo
        # print("\n" + "="*70)
        # demo_classification_only()
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted.")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
