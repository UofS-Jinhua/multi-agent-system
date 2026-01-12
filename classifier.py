"""
Question Classifier
Routes user questions to appropriate specialized agents based on domain classification.
This is the entry point for all user queries.
"""

import requests
from typing import List, Dict, Optional
import json
from agent_router import AgentInfo
from knowledge_base import db, gemini

class QuestionClassifier:
    def __init__(self, classifier_url: str = "http://localhost:7999"):
        """
        Initialize the classifier
        
        Args:
            classifier_url: URL of the dedicated classifier agent (4B model on port 7999)
        """
        self.classifier_url = classifier_url
        self.agents: Dict[str, AgentInfo] = {}
    
    def register_agent(self, name: str, url: str, domain: str, description: str):
        """Register an agent that can handle specific domain questions"""
        self.agents[name] = AgentInfo(name, url, domain, description)
        print(f"[Classifier] Registered agent: {name} ({domain})")
    
    def get_all_agents(self) -> List[Dict]:
        """Get list of all registered agents"""
        return [agent.to_dict() for agent in self.agents.values()]
    
    def classify_and_route(self, question: str) -> Dict:
        """
        Classify a question and route to the appropriate agent.
        The classifier itself does NOT answer - it only determines which agent should handle it.
        
        Returns: {
            "domain": str,
            "target_agent": str,
            "target_url": str,
            "confidence": float,
            "reasoning": str
        }
        """
        # Build agent list for classification prompt
        agent_list = "\n".join([
            f"- {agent.domain}: {agent.description}"
            for agent in self.agents.values()
        ])
        
        classification_prompt = f"""You are a question classifier. Analyze the question and determine which expert domain it belongs to.

            Available expert domains:
            {agent_list}

            Question: "{question}"

            Determine which domain this question belongs to. Output ONLY valid JSON:

            {{
                "domain": "the domain name (mathematics/physics/programming/etc)",
                "confidence": 0.95,
                "reasoning": "brief explanation why"
        }}"""

        try:
            response = requests.post(
                f"{self.classifier_url}/v1/chat/completions",
                json={
                    "model": "classifier",
                    "messages": [
                        {"role": "system", "content": "You are a question classifier. Output ONLY valid JSON. No thinking tags, no extra text."},
                        {"role": "user", "content": classification_prompt}
                    ],
                    "max_tokens": 512,
                    "temperature": 0.1,
                    "stop": ["</think>", "\n\n\n", "}\n\n"]
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"].strip()
                
                # Clean up response
                if "<think>" in content:
                    think_end = content.find("</think>")
                    if think_end != -1:
                        content = content[think_end + 8:].strip()
                
                if '```json' in content:
                    start = content.find('```json') + 7
                    end = content.find('```', start)
                    content = content[start:end].strip()
                elif '```' in content:
                    start = content.find('```') + 3
                    end = content.find('```', start)
                    content = content[start:end].strip()
                
                # Parse JSON
                try:
                    classification = json.loads(content)
                    domain = classification.get("domain", "general")
                    
                    # Find the target agent
                    target_agent = self._get_agent_by_domain(domain)
                    
                    if target_agent:
                        print(f"[Classifier] Routing to {target_agent.name} ({domain})")
                        return {
                            "domain": domain,
                            "target_agent": target_agent.name,
                            "target_url": target_agent.url,
                            "confidence": classification.get("confidence", 0.8),
                            "reasoning": classification.get("reasoning", "")
                        }
                    else:
                        # Fallback to first available agent
                        fallback = list(self.agents.values())[0]
                        return {
                            "domain": domain,
                            "target_agent": fallback.name,
                            "target_url": fallback.url,
                            "confidence": 0.5,
                            "reasoning": f"No agent found for {domain}, using fallback"
                        }
                        
                except json.JSONDecodeError:
                    # Try to extract JSON
                    start = content.find('{')
                    end = content.rfind('}') + 1
                    if start != -1 and end > start:
                        json_str = content[start:end]
                        try:
                            classification = json.loads(json_str)
                            domain = classification.get("domain", "general")
                            target_agent = self._get_agent_by_domain(domain)
                            if target_agent:
                                return {
                                    "domain": domain,
                                    "target_agent": target_agent.name,
                                    "target_url": target_agent.url,
                                    "confidence": classification.get("confidence", 0.7),
                                    "reasoning": classification.get("reasoning", "")
                                }
                        except:
                            pass
            
            # Fallback if classification fails
            fallback = list(self.agents.values())[0]
            return {
                "domain": "general",
                "target_agent": fallback.name,
                "target_url": fallback.url,
                "confidence": 0.3,
                "reasoning": "Classification failed, using fallback"
            }
            
        except Exception as e:
            print(f"[Classifier] Error during classification: {e}")
            fallback = list(self.agents.values())[0]
            return {
                "domain": "general",
                "target_agent": fallback.name,
                "target_url": fallback.url,
                "confidence": 0.3,
                "reasoning": f"Error: {str(e)}"
            }
    
    def ask(self, question: str, max_tokens: int = 512) -> Dict:
        """
        Complete workflow: Classify question, route to agent, get answer
        Fallback to Gemini if agent fails or confidence is low.
        """
        # Step 1: Classify and determine target agent
        classification = self.classify_and_route(question)
        
        # Check confidence - if too low, go straight to Gemini
        if classification.get("confidence", 1.0) < 0.4:
            print(f"[Classifier] Low confidence ({classification.get('confidence')}), trying Gemini fallback...")
            gemini_answer = gemini.ask(question)
            if gemini_answer:
                db.add_entry(question, gemini_answer, source="gemini_low_confidence")
                return {
                    "question": question,
                    "classification": classification,
                    "answer": gemini_answer,
                    "success": True,
                    "source": "gemini"
                }
        
        # Step 2: Send question to the target agent
        target_url = classification["target_url"]
        
        try:
            response = requests.post(
                f"{target_url}/v1/chat/completions",
                json={
                    "model": "agent",
                    "messages": [
                        {"role": "user", "content": question}
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.7
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result["choices"][0]["message"]["content"]
                
                return {
                    "question": question,
                    "classification": classification,
                    "answer": answer,
                    "success": True,
                    "source": "local_agent"
                }
            else:
                print(f"[Classifier] Agent failed (HTTP {response.status_code}), trying Gemini fallback...")
                # Fallback to Gemini
                gemini_answer = gemini.ask(question)
                if gemini_answer:
                    db.add_entry(question, gemini_answer, source="gemini_agent_failure")
                    return {
                        "question": question,
                        "classification": classification,
                        "answer": gemini_answer,
                        "success": True,
                        "source": "gemini"
                    }
                
                return {
                    "question": question,
                    "classification": classification,
                    "answer": None,
                    "success": False,
                    "error": f"HTTP {response.status_code}"
                }
                
        except Exception as e:
            print(f"[Classifier] Agent error ({str(e)}), trying Gemini fallback...")
            # Fallback to Gemini
            gemini_answer = gemini.ask(question)
            if gemini_answer:
                db.add_entry(question, gemini_answer, source="gemini_agent_exception")
                return {
                    "question": question,
                    "classification": classification,
                    "answer": gemini_answer,
                    "success": True,
                    "source": "gemini"
                }
                
            return {
                "question": question,
                "classification": classification,
                "answer": None,
                "success": False,
                "error": str(e)
            }
    
    def _get_agent_by_domain(self, domain: str) -> Optional[AgentInfo]:
        """Get agent by domain"""
        for agent in self.agents.values():
            if agent.domain.lower() == domain.lower():
                return agent
        return None
