"""
Demo: Question Classifier with Agent Router
Shows two-tier system:
1. Classifier (entry point) - Routes questions to agents
2. Agent Router (verification) - Agents double-check and can redirect if needed
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classifier import QuestionClassifier
from agent_router import AgentRouter

def print_section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")

def demo_full_system():
    # Initialize classifier (entry point) - uses dedicated 4B model
    classifier = QuestionClassifier(classifier_url="http://localhost:7999")
    
    # Initialize agent router (for verification/double-checking)
    router = AgentRouter()
    
    # Register agents in both systems (8B specialist models)
    agents_config = [
        {
            "name": "Math-Expert",
            "url": "http://localhost:8000",
            "domain": "mathematics",
            "description": "Expert in mathematics, algebra, calculus, statistics"
        },
        {
            "name": "Physics-Expert",
            "url": "http://localhost:8002",
            "domain": "physics",
            "description": "Expert in physics, mechanics, thermodynamics, quantum physics"
        }
    ]
    
    for agent in agents_config:
        classifier.register_agent(**agent)
        router.register_agent(**agent)
    
    print_section("Two-Tier Multi-Agent System")
    
    print("System Architecture:")
    print("  User → Classifier (initial routing) → Agent")
    print("         Agent → Agent Router (verification) → Correct Agent (if needed)")
    print()
    
    print("Registered Agents:")
    for agent in classifier.get_all_agents():
        print(f"  [{agent['name']}]")
        print(f"    Domain: {agent['domain']}")
        print(f"    URL: {agent['url']}")
        print()
    
    # Test cases
    test_cases = [
        {
            "question": "Solve: 2x + 5 = 15",
            "description": "Math question - should go to Math-Expert directly"
        },
        {
            "question": "What is Newton's second law of motion?",
            "description": "Physics question - classifier should route to Physics-Expert"
        },
        {
            "question": "Calculate the derivative of x^3 + 2x",
            "description": "Calculus question - should go to Math-Expert"
        },
        {
            "question": "Explain quantum entanglement",
            "description": "Advanced physics - should route to Physics-Expert"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print_section(f"Test Case {i}")
        
        print(f"Question: {test['question']}")
        print(f"Description: {test['description']}")
        print("\n--- Step 1: Classifier Routes Question ---")
        
        # Get classification (without answering)
        classification = classifier.classify_and_route(test['question'])
        
        print(f"Domain Identified: {classification['domain']}")
        print(f"Target Agent: {classification['target_agent']}")
        print(f"Confidence: {classification['confidence']:.2f}")
        print(f"Reasoning: {classification['reasoning']}")
        
        print("\n--- Step 2: Agent Processes (with Router verification) ---")
        
        # Agent processes with router verification
        routing_result = router.route_question(
            question=test['question'],
            from_agent_url=classification['target_url']
        )
        
        if routing_result['hops'] > 0:
            print(f"[Router] Verification triggered - redirected after {routing_result['hops']} hop(s)")
            for entry in routing_result['routing_history']:
                agent_name = router._get_agent_by_url(entry['agent_url'])
                agent_name = agent_name.name if agent_name else "Unknown"
                print(f"  Hop {entry['hop']}: {agent_name}")
                print(f"    Decision: is_my_domain={entry['classification']['is_my_domain']}")
                if not entry['classification']['is_my_domain']:
                    print(f"    Redirect to: {entry['classification']['suggested_domain']}")
        else:
            print(f"[Router] No verification needed - {classification['target_agent']} accepted the question")
        
        print(f"\nFinal Agent: {routing_result['final_agent']}")
        
        # Get answer from final agent
        print("\n--- Step 3: Getting Answer ---")
        result = classifier.ask(test['question'], max_tokens=1024)
        
        if result['success']:
            print(f"Answer: {result['answer'][:200]}...")
        else:
            print(f"Error: {result.get('error', 'Unknown error')}")
        
        print()


def demo_classifier_only():
    """Demo showing classifier-only mode (without router verification)"""
    print_section("Classifier-Only Mode (Simple Routing)")
    
    # Use dedicated classifier (4B model)
    classifier = QuestionClassifier(classifier_url="http://localhost:7999")
    
    classifier.register_agent(
        name="Math-Expert",
        url="http://localhost:8000",
        domain="mathematics",
        description="Expert in mathematics"
    )
    
    classifier.register_agent(
        name="Physics-Expert",
        url="http://localhost:8002",
        domain="physics",
        description="Expert in physics"
    )
    
    questions = [
        "What is 25% of 80?",
        "Explain gravity"
    ]
    
    for q in questions:
        print(f"\nQuestion: {q}")
        result = classifier.ask(q)
        
        if result['success']:
            print(f"→ Routed to: {result['classification']['target_agent']}")
            print(f"→ Answer: {result['answer'][:100]}...")
        print()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--simple":
        demo_classifier_only()
    else:
        demo_full_system()
