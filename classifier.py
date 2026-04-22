"""
Question Classifier
Routes user questions to appropriate specialized agents based on domain classification.
This is the entry point for all user queries.
"""

import requests
from typing import List, Dict, Optional
import json
import time
import os
from agent_router import AgentInfo, AgentRouter
from knowledge_base import db


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"[Classifier] Invalid integer for {name}: {value!r}. Using default {default}.")
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        print(f"[Classifier] Invalid float for {name}: {value!r}. Using default {default}.")
        return default

class QuestionClassifier:
    def __init__(self, classifier_url: Optional[str] = None):
        """
        Initialize the classifier
        
        Args:
            classifier_url: URL of the dedicated classifier agent (4B model). If not provided, will use environment variable AGENT_CLASSIFIER_URL or default to http://localhost:7999
        """
        self.classifier_url = classifier_url or os.getenv("AGENT_CLASSIFIER_URL", "http://localhost:7999")
        self.agents: Dict[str, AgentInfo] = {}
        self.router = AgentRouter()
    
    def register_agent(self, name: str, url: str, domain: str, description: str):
        """Register an agent that can handle specific domain questions"""
        self.agents[name] = AgentInfo(name, url, domain, description)
        self.router.register_agent(name, url, domain, description)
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
            classify_max_tokens = _env_int("CLASSIFIER_CLASSIFY_MAX_TOKENS", 1024)
            classify_temperature = _env_float("CLASSIFIER_CLASSIFY_TEMPERATURE", 0.1)
            response = requests.post(
                f"{self.classifier_url}/v1/chat/completions",
                json={
                    "model": "classifier",
                    "messages": [
                        {"role": "system", "content": "You are a question classifier. Output ONLY valid JSON. No thinking tags, no extra text."},
                        {"role": "user", "content": classification_prompt}
                    ],
                    "max_tokens": classify_max_tokens,
                    "temperature": classify_temperature,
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
    
    def ask(self, question: str, max_tokens: Optional[int] = None, force_teacher: bool = False, rejected_agent_response: Optional[str] = None, original_timestamp: Optional[float] = None) -> Dict:
        """
        Complete workflow: Classify question, route to agent, get answer
        Router handles fallback (Teacher first, Gemini backup) if agent fails.
        If force_teacher is True, we bypass classification/routing and send directly to teacher.
        """
        start_time = time.time()
        effective_max_tokens = max_tokens if max_tokens is not None else _env_int("CLASSIFIER_ASK_MAX_TOKENS", 1024)

        if force_teacher:
            print("[Classifier] Forcing routing directly to Teacher...")
            from knowledge_base import teacher
            
            prompt = question
            if rejected_agent_response:
                prompt = (
                    f"The user asked: '{question}'.\n"
                    f"An assistant previously answered with: '{rejected_agent_response}'.\n"
                    f"The user found this previous answer insufficient or incorrect. "
                    f"Please provide a better, more detailed, and correct response."
                )
            
            teacher_answer = teacher.ask(prompt)
            success = bool(teacher_answer)
            source = "teacher" if success else "unknown"
            
            final_payload = {
                "question": question,
                "classification": {"domain": "forced_teacher", "confidence": 1.0, "target_agent": "Teacher"},
                "answer": teacher_answer,
                "success": success,
                "source": source,
                "retrieval": {},
                "routing_details": {"forced": True, "final_agent": "Teacher", "final_url": teacher.teacher_url},
                "error": None if success else "Teacher failed to respond"
            }
            
            timestamp = time.time()
            db.add_record({
                "metadata": {
                    "timestamp": timestamp,
                    "forced_teacher": True,
                    "original_timestamp": original_timestamp
                },
                "input": {
                    "question": question,
                    "max_tokens": effective_max_tokens,
                    "rejected_agent_response": rejected_agent_response
                },
                "classification": final_payload["classification"],
                "routing": final_payload["routing_details"],
                "response": {
                    "answer": teacher_answer,
                    "success": success,
                    "source": source
                },
                "diagnostics": {
                    "low_confidence": False,
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "retrieval": {},
                    "logged_by": "classifier"
                }
            })
            final_payload["metadata"] = {"timestamp": timestamp}
            return final_payload

        # Step 1: Classify and determine target agent
        classification = self.classify_and_route(question)
        low_confidence = classification.get("confidence", 1.0) < 0.4
        
        # Check confidence - if too low, just log it but allow the Agents to verify
        if low_confidence:
            # print(f"[Classifier] Low confidence ({classification.get('confidence')}), trying Gemini fallback...")
            # gemini_answer = gemini.ask(question)
            # if gemini_answer:
            #     db.add_entry(question, gemini_answer, source="gemini_low_confidence")
            #     return {
            #         "question": question,
            #         "classification": classification,
            #         "answer": gemini_answer,
            #         "success": True,
            #         "source": "gemini"
            #     }
            print(f"[Classifier] Low confidence ({classification.get('confidence')}), proceeding with routing for verification...")
        
        # Step 2: Use Router to ask the target agent (with verification)
        target_url = classification["target_url"]
        print(f"[Classifier] Delegating to Router starting with: {target_url}")
        
        routing_result = self.router.ask_with_routing(question, target_url, effective_max_tokens, log_response=False)
        final_payload = {
            "question": question,
            "classification": classification,
            "answer": routing_result.get("answer"),
            "success": routing_result.get("success", False),
            "source": routing_result.get("source", "unknown"),
            "retrieval": routing_result.get("retrieval", {}),
            "routing_details": routing_result.get("routing"),
            "error": routing_result.get("error")
        }
        
        timestamp = time.time()
        final_payload["metadata"] = {"timestamp": timestamp}

        db.add_record({
            "metadata": {
                "timestamp": timestamp
            },
            "input": {
                "question": question,
                "max_tokens": effective_max_tokens
            },
            "classification": classification,
            "routing": routing_result.get("routing"),
            "response": {
                "answer": routing_result.get("answer"),
                "success": routing_result.get("success", False),
                "source": routing_result.get("source", "unknown")
            },
            "diagnostics": {
                "low_confidence": low_confidence,
                "latency_ms": int((time.time() - start_time) * 1000),
                "retrieval": routing_result.get("retrieval", {}),
                "logged_by": "classifier"
            }
        })
        
        # The router handles fallback internally (Teacher -> Gemini)
        # We just need to package the result with the initial classification info
        return final_payload
    
    def _get_agent_by_domain(self, domain: str) -> Optional[AgentInfo]:
        """Get agent by domain"""
        for agent in self.agents.values():
            if agent.domain.lower() == domain.lower():
                return agent
        return None
