"""
Agent Router System
Allows agents to check if questions belong to their domain and route to appropriate experts
"""

import requests
from typing import List, Dict, Optional
import json
import time
import os
from dotenv import load_dotenv
from knowledge_base import db, gemini, teacher
from agent_memory import (
    MemoryConfig,
    DomainMemoryRetriever,
    should_use_retrieval,
    build_retrieval_context,
    sanitize_retrieval_text,
    is_retrieval_example_injectable,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Support both conventional .env and a user-provided .venv config file.
for env_filename in (".env", ".venv"):
    env_path = os.path.join(BASE_DIR, env_filename)
    if os.path.isfile(env_path):
        load_dotenv(env_path, override=True)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"[Router] Invalid integer for {name}: {value!r}. Using default {default}.")
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        print(f"[Router] Invalid float for {name}: {value!r}. Using default {default}.")
        return default


def _build_retrieval_debug_previews(
    examples: List[Dict],
    max_examples_chars: int,
    max_items: int,
) -> List[Dict]:
    """Build visibility metadata only; it does not affect the prompt sent to the model."""
    previews: List[Dict] = []
    total_chars = 0

    included_idx = 0
    for item in examples:
        if not is_retrieval_example_injectable(item):
            continue

        included_idx += 1
        sanitized_question = sanitize_retrieval_text(str(item.get("question", "")))
        sanitized_answer = sanitize_retrieval_text(str(item.get("answer", "")))
        block = (
            f"Example {included_idx} (similarity={item['score']:.2f}, source={item.get('source', 'local_agent')}):\n"
            f"Q: {sanitized_question}\n"
            f"A: {sanitized_answer}\n"
        )
        if total_chars + len(block) > max_examples_chars:
            break
        total_chars += len(block)

        if len(previews) < max_items:
            previews.append(
                {
                    "score": float(item.get("score", 0.0)),
                    "source": item.get("source", "local_agent"),
                    "question_preview": sanitized_question[:140],
                    "answer_preview": sanitized_answer.replace("\n", " ")[:180],
                }
            )

    return previews

class AgentInfo:
    def __init__(self, name: str, url: str, domain: str, description: str):
        self.name = name
        self.url = url
        self.domain = domain
        self.description = description
    
    def to_dict(self):
        return {
            "name": self.name,
            "url": self.url,
            "domain": self.domain,
            "description": self.description
        }

class AgentRouter:
    def __init__(self):
        self.agents: Dict[str, AgentInfo] = {}
        self.memory_config = MemoryConfig.from_env()
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "User_Data")
        self.memory_retriever = DomainMemoryRetriever(data_dir)
    
    def register_agent(self, name: str, url: str, domain: str, description: str):
        """Register an agent in the router"""
        self.agents[name] = AgentInfo(name, url, domain, description)
        print(f"[Router] Registered agent: {name} ({domain})")
    
    def get_all_agents(self) -> List[Dict]:
        """Get list of all registered agents"""
        return [agent.to_dict() for agent in self.agents.values()]
    
    def get_agent_by_domain(self, domain: str) -> Optional[AgentInfo]:
        """Get agent by domain"""
        for agent in self.agents.values():
            if agent.domain.lower() == domain.lower():
                return agent
        return None
    
    def classify_question(self, question: str, current_agent_url: str) -> Dict:
        """
        Ask the current agent to classify if the question belongs to its domain
        Returns: {"is_my_domain": bool, "suggested_domain": str, "confidence": float}
        """
        
        # First, get the agent's system prompt to understand its domain
        agent_info = self._get_agent_by_url(current_agent_url)
        agent_domain = agent_info.domain if agent_info else "general"
        
        classification_prompt = f"""Your domain: {agent_domain}

            Question: "{question}"

            Is this question about {agent_domain}? Answer with JSON only.

            Rules:
            - If question is about {agent_domain}: set "is_my_domain" to true
            - If question is about a different field: set "is_my_domain" to false AND specify which field in "suggested_domain"

            Output ONLY this JSON (no other text):
            {{
                "is_my_domain": false,
                "suggested_domain": "the correct domain (mathematics/physics/general)",
                "confidence": 0.95,
                "reasoning": "one sentence why"
            }}"""

        try:
            classify_max_tokens = _env_int("ROUTER_CLASSIFY_MAX_TOKENS", 4096)
            classify_temperature = _env_float("ROUTER_CLASSIFY_TEMPERATURE", 0.1)
            response = requests.post(
                f"{current_agent_url}/v1/chat/completions",
                json={
                    "model": "classifier",
                    "messages": [
                        {"role": "system", "content": "You are a domain classifier. Output ONLY valid JSON. No thinking tags, no extra text."},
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
                
                # Clean up the response - remove thinking tags if present
                if "<think>" in content:
                    # Remove everything before </think>
                    think_end = content.find("</think>")
                    if think_end != -1:
                        content = content[think_end + 8:].strip()
                
                # Remove any markdown code blocks
                if '```json' in content:
                    start = content.find('```json') + 7
                    end = content.find('```', start)
                    content = content[start:end].strip()
                elif '```' in content:
                    start = content.find('```') + 3
                    end = content.find('```', start)
                    content = content[start:end].strip()
                
                # Try to parse JSON
                try:
                    classification = json.loads(content)
                    return classification
                except json.JSONDecodeError:
                    
                    # Try to find JSON within the content
                    start = content.find('{')
                    end = content.rfind('}') + 1
                    if start != -1 and end > start:
                        json_str = content[start:end]
                        try:
                            classification = json.loads(json_str)
                            return classification
                        except:
                            pass
            
            return {
                "is_my_domain": True,
                "suggested_domain": agent_domain,
                "confidence": 0.3,
                "reasoning": "Failed to classify, keeping current agent"
            }
            
        except Exception as e:
            print(f"[Router] Error: {e}")
            return {
                "is_my_domain": True,
                "suggested_domain": agent_domain,
                "confidence": 0.3,
                "reasoning": f"Error: {str(e)}"
            }
    
    def route_question(self, question: str, from_agent_url: str, max_hops: int = 3) -> Dict:
        """
        Route a question to the appropriate agent
        Returns: {"agent": str, "url": str, "reasoning": str, "hops": int}
        """
        current_url = from_agent_url
        hops = 0
        routing_history = []
        
        while hops < max_hops:
            # Classify with current agent
            classification = self.classify_question(question, current_url)
            
            routing_history.append({
                "hop": hops + 1,
                "agent_url": current_url,
                "classification": classification
            })
            
            # If current agent can handle it, stop routing
            if classification.get("is_my_domain", False):
                current_agent = self._get_agent_by_url(current_url)
                return {
                    "final_agent": current_agent.name if current_agent else "Unknown",
                    "final_url": current_url,
                    "routing_history": routing_history,
                    "hops": hops
                }
            
            # Try to route to suggested domain
            suggested_domain = classification.get("suggested_domain", "general")
            target_agent = self.get_agent_by_domain(suggested_domain)
            
            if target_agent and target_agent.url != current_url:
                current_url = target_agent.url
                hops += 1
            else:
                # No better agent found, stay with current
                break
        
        # Max hops reached or no better agent found
        current_agent = self._get_agent_by_url(current_url)
        return {
            "final_agent": current_agent.name if current_agent else "Unknown",
            "final_url": current_url,
            "routing_history": routing_history,
            "hops": hops,
            "note": "Max hops reached or no better agent found"
        }
    
    def _get_agent_by_url(self, url: str) -> Optional[AgentInfo]:
        """Get agent by URL"""
        for agent in self.agents.values():
            if agent.url == url:
                return agent
        return None
    
    def ask_with_routing(self, question: str, initial_agent_url: str, max_tokens: Optional[int] = None, log_response: bool = True) -> Dict:
        """
        Ask a question with automatic routing to the best agent
        """
        start_time = time.time()

        agent_max_tokens = max_tokens if max_tokens is not None else _env_int("ROUTER_AGENT_MAX_TOKENS", 4096)
        agent_temperature = _env_float("ROUTER_AGENT_TEMPERATURE", 0.7)

        # First, route to find the best agent
        routing_result = self.route_question(question, initial_agent_url)
        
        final_url = routing_result["final_url"]
        final_agent = self._get_agent_by_url(final_url)
        final_domain = final_agent.domain.lower() if final_agent else "general"

        retrieval_meta = {
            "enabled": self.memory_config.enabled,
            "used": False,
            "domain": final_domain,
            "retrieved_count": 0,
            "top_score": 0.0,
            "strategy": "direct",
            "injected_count": 0,
            "injected_examples": []
        }

        user_prompt = question

        if self.memory_config.enabled and self.memory_config.allows_domain(final_domain):
            retrieval_start = time.time()
            retrieved = self.memory_retriever.search(
                question=question,
                domain=final_domain,
                top_k=self.memory_config.top_k
            )
            if should_use_retrieval(retrieved, self.memory_config.min_similarity):
                user_prompt = build_retrieval_context(
                    question=question,
                    examples=retrieved,
                    max_examples_chars=self.memory_config.max_examples_chars,
                    max_injected_examples=self.memory_config.max_injected_examples,
                )
                injected_examples = _build_retrieval_debug_previews(
                    examples=retrieved,
                    max_examples_chars=self.memory_config.max_examples_chars,
                    max_items=self.memory_config.max_injected_examples,
                )
                retrieval_meta["used"] = True
                retrieval_meta["strategy"] = "retrieval_augmented"
                retrieval_meta["injected_count"] = len(injected_examples)
                retrieval_meta["injected_examples"] = injected_examples

            retrieval_meta["retrieved_count"] = len(retrieved)
            retrieval_meta["top_score"] = float(retrieved[0]["score"]) if retrieved else 0.0
            retrieval_meta["latency_ms"] = int((time.time() - retrieval_start) * 1000)
        
        # Ask the final agent
        try:
            response = requests.post(
                f"{final_url}/v1/chat/completions",
                json={
                    "model": "agent",
                    "messages": [
                        {"role": "user", "content": user_prompt}
                    ],
                    "max_tokens": agent_max_tokens,
                    "temperature": agent_temperature
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result["choices"][0]["message"]["content"]

                if log_response:
                    db.add_record({
                        "metadata": {
                            "timestamp": time.time()
                        },
                        "input": {
                            "question": question,
                            "max_tokens": agent_max_tokens
                        },
                        "classification": {},
                        "routing": routing_result,
                        "response": {
                            "answer": answer,
                            "success": True,
                            "source": "local_agent"
                        },
                        "diagnostics": {
                            "latency_ms": int((time.time() - start_time) * 1000),
                            "logged_by": "agent_router",
                            "retrieval": retrieval_meta
                        }
                    })
                
                return {
                    "question": question,
                    "answer": answer,
                    "routing": routing_result,
                    "retrieval": retrieval_meta,
                    "success": True,
                    "source": "local_agent"
                }
            else:
                # Agent returned error status
                print(f"[Router] Agent request failed (HTTP {response.status_code}), trying Teacher fallback...")
                raise Exception(f"HTTP {response.status_code}")
                
        except Exception as e:
            print(f"[Router] Agent interaction failed ({str(e)}), trying Teacher fallback...")
            
            # Primary fallback to local Teacher model (Qwen 30B)
            teacher_answer = teacher.ask(question)
            if teacher_answer:
                if log_response:
                    db.add_record({
                        "metadata": {
                            "timestamp": time.time()
                        },
                        "input": {
                            "question": question,
                            "max_tokens": agent_max_tokens
                        },
                        "classification": {},
                        "routing": {
                            **routing_result,
                            "fallback_triggered": True,
                            "fallback_from": "local_agent",
                            "fallback_reason": str(e)
                        },
                        "response": {
                            "answer": teacher_answer,
                            "success": True,
                            "source": "teacher"
                        },
                        "diagnostics": {
                            "latency_ms": int((time.time() - start_time) * 1000),
                            "logged_by": "agent_router",
                            "retrieval": retrieval_meta
                        }
                    })
                return {
                    "question": question,
                    "answer": teacher_answer,
                    "routing": routing_result,
                    "retrieval": retrieval_meta,
                    "success": True,
                    "source": "teacher"
                }

            # Secondary fallback to Gemini API (if configured)
            print("[Router] Teacher fallback unavailable, trying Gemini fallback...")
            gemini_answer = gemini.ask(question)
            if gemini_answer:
                if log_response:
                    db.add_record({
                        "metadata": {
                            "timestamp": time.time()
                        },
                        "input": {
                            "question": question,
                            "max_tokens": agent_max_tokens
                        },
                        "classification": {},
                        "routing": {
                            **routing_result,
                            "fallback_triggered": True,
                            "fallback_from": "teacher",
                            "fallback_reason": str(e)
                        },
                        "response": {
                            "answer": gemini_answer,
                            "success": True,
                            "source": "gemini"
                        },
                        "diagnostics": {
                            "latency_ms": int((time.time() - start_time) * 1000),
                            "logged_by": "agent_router",
                            "retrieval": retrieval_meta
                        }
                    })
                return {
                    "question": question,
                    "answer": gemini_answer,
                    "routing": routing_result,
                    "retrieval": retrieval_meta,
                    "success": True,
                    "source": "gemini"
                }
            
            return {
                "question": question,
                "answer": None,
                "routing": routing_result,
                "retrieval": retrieval_meta,
                "success": False,
                "error": str(e)
            }


