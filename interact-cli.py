"""
Interactive tester for the multi-agent gateway.

Features:
- Creates topic-based conversations.
- Sends questions through the gateway/classifier pipeline.
- Prints classification, routing, fallback source, retrieval info, and answer.
- Supports continuing sub-questions in the same topic.
- Supports starting a brand-new topic with clean context.
"""

from __future__ import annotations

import argparse
import json
import time
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from dotenv import load_dotenv

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Support both conventional .env and a user-provided .venv config file.
for env_filename in (".env", ".venv"):
    env_path = os.path.join(BASE_DIR, env_filename)
    if os.path.isfile(env_path):
        load_dotenv(env_path, override=True)


@dataclass
class Turn:
    question: str
    answer: str
    timestamp: Optional[float] = None


@dataclass
class Topic:
    topic_id: int
    name: str
    turns: List[Turn] = field(default_factory=list)


class MultiAgentInteractiveTester:
    def __init__(self, gateway_url: str, timeout: int = 120, context_window: int = 6):
        self.gateway_url = gateway_url.rstrip("/")
        self.ask_url = f"{self.gateway_url}/ask"
        self.health_url = f"{self.gateway_url}/health"
        self.timeout = timeout
        self.context_window = max(0, context_window)

        self.topics: Dict[int, Topic] = {}
        self.next_topic_id = 1
        self.current_topic_id: Optional[int] = None

    def run(self) -> None:
        self._print_banner()
        if not self._check_gateway():
            print("Gateway is not reachable. Start services first: python start_multi_agents.py")
            return

        self._create_topic("topic-1")
        self._print_help()

        while True:
            topic = self._current_topic()
            if topic is None:
                self._create_topic(f"topic-{self.next_topic_id}")
                topic = self._current_topic()

            user_input = input(f"\n[{topic.name}] You> ").strip()

            if not user_input:
                continue

            if user_input.startswith("/"):
                if self._handle_command(user_input):
                    break
                self._print_command_reminder()
                continue

            try:
                payload_question = self._build_question_with_context(topic, user_input)
                result, latency_ms = self._ask_gateway(payload_question)
                self._print_result(result, latency_ms)

                answer = str(result.get("answer", ""))
                ts = result.get("metadata", {}).get("timestamp")
                topic.turns.append(Turn(question=user_input, answer=answer, timestamp=ts))
                self._print_command_reminder()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"Request failed: {exc}")
                self._print_command_reminder()

    def _print_banner(self) -> None:
        print("=" * 78)
        print(" Multi-Agent Interactive Topic Tester")
        print("=" * 78)
        print(f"Gateway: {self.gateway_url}")

    def _print_help(self) -> None:
        print("\nCommands:")
        print("  /help                     Show commands")
        print("  /new [topic-name]         Start a new clean topic")
        print("  /topics                   List topics")
        print("  /switch <topic-id>        Switch to an existing topic")
        print("  /clear                    Clear turns in current topic")
        print("  /show                     Show turns in current topic")
        print("  /teacher <question>       Force the Teacher to answer a question directly")
        print("                            (If answering the last question, it will log as a rejected agent response)")
        print("  /quit                     Exit")
        print("\nType a question directly to query the system.")

    def _print_command_reminder(self) -> None:
        print("\nCommands: /help  /new [name]  /topics  /switch <id>  /clear  /show  /teacher <q>  /quit")

    def _check_gateway(self) -> bool:
        try:
            response = requests.get(self.health_url, timeout=10)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def _create_topic(self, name: Optional[str]) -> None:
        topic_name = name.strip() if name else f"topic-{self.next_topic_id}"
        topic = Topic(topic_id=self.next_topic_id, name=topic_name)
        self.topics[topic.topic_id] = topic
        self.current_topic_id = topic.topic_id
        self.next_topic_id += 1
        print(f"\nStarted new topic: #{topic.topic_id} {topic.name}")
        print("Topic context is clean.")

    def _current_topic(self) -> Optional[Topic]:
        if self.current_topic_id is None:
            return None
        return self.topics.get(self.current_topic_id)

    def _handle_command(self, raw: str) -> bool:
        parts = raw.split(maxsplit=1)
        command = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if command == "/help":
            self._print_help()
            return False

        if command == "/new":
            self._create_topic(arg if arg else None)
            return False

        if command == "/topics":
            self._print_topics()
            return False

        if command == "/switch":
            self._switch_topic(arg)
            return False

        if command == "/clear":
            topic = self._current_topic()
            if topic is None:
                print("No active topic.")
                return False
            topic.turns.clear()
            print(f"Cleared topic #{topic.topic_id} ({topic.name}) context.")
            return False

        if command == "/show":
            self._show_current_topic()
            return False

        if command == "/teacher":
            self._handle_teacher(arg)
            return False

        if command == "/quit":
            print("Exiting tester.")
            return True

        print(f"Unknown command: {command}")
        print("Type /help for available commands.")
        return False

    def _handle_teacher(self, raw_question: str) -> None:
        topic = self._current_topic()
        if topic is None:
            print("No active topic.")
            return

        question = raw_question
        rejected_answer = None
        orig_ts = None
        
        if not question and topic.turns:
            # If no question given, assume they want the teacher to re-answer the last question.
            last_turn = topic.turns[-1]
            question = last_turn.question
            rejected_answer = last_turn.answer
            orig_ts = last_turn.timestamp
            print(f"[Teacher Override] Re-asking last question: {question}")
        elif not question:
            print("Usage: /teacher <question> or just /teacher to re-ask the last question")
            return

        payload_question = self._build_question_with_context(topic, question)
        try:
            result, latency_ms = self._ask_gateway(payload_question, force_teacher=True, rejected_agent_response=rejected_answer, original_timestamp=orig_ts)
            self._print_result(result, latency_ms)

            answer = str(result.get("answer", ""))
            ts = result.get("metadata", {}).get("timestamp")
            
            # Since user overrode it, let's treat the teacher's answer as the current truth
            topic.turns.append(Turn(question=question, answer=answer, timestamp=ts))
        except Exception as exc:
            print(f"Request failed: {exc}")

    def _print_topics(self) -> None:
        if not self.topics:
            print("No topics found.")
            return
        print("\nTopics:")
        for topic_id in sorted(self.topics):
            topic = self.topics[topic_id]
            marker = "*" if topic_id == self.current_topic_id else " "
            print(f" {marker} #{topic.topic_id:<2} {topic.name:<20} turns={len(topic.turns)}")

    def _switch_topic(self, arg: str) -> None:
        if not arg:
            print("Usage: /switch <topic-id>")
            return
        try:
            topic_id = int(arg)
        except ValueError:
            print("Topic id must be an integer.")
            return

        if topic_id not in self.topics:
            print(f"Topic #{topic_id} does not exist.")
            return

        self.current_topic_id = topic_id
        topic = self.topics[topic_id]
        print(f"Switched to topic #{topic.topic_id} ({topic.name}).")

    def _show_current_topic(self) -> None:
        topic = self._current_topic()
        if topic is None:
            print("No active topic.")
            return

        print(f"\nTopic #{topic.topic_id}: {topic.name}")
        if not topic.turns:
            print("No turns yet.")
            return

        for i, turn in enumerate(topic.turns, start=1):
            print(f"{i}. Q: {turn.question}")
            preview = turn.answer.strip().replace("\n", " ")
            if len(preview) > 180:
                preview = preview[:177] + "..."
            print(f"   A: {preview}")

    def _build_question_with_context(self, topic: Topic, question: str) -> str:
        if self.context_window == 0 or not topic.turns:
            return question

        recent_turns = topic.turns[-self.context_window :]
        context_lines = [f"Topic: {topic.name}", "Conversation history:"]
        for idx, turn in enumerate(recent_turns, start=1):
            context_lines.append(f"{idx}. User: {turn.question}")
            context_lines.append(f"{idx}. Assistant: {turn.answer}")

        context_lines.append("Current user question:")
        context_lines.append(question)

        return "\n".join(context_lines)

    def _ask_gateway(self, question: str, force_teacher: bool = False, rejected_agent_response: Optional[str] = None, original_timestamp: Optional[float] = None) -> tuple[Dict, int]:
        start = time.time()
        
        payload = {"question": question}
        if force_teacher:
            payload["force_teacher"] = force_teacher
        if rejected_agent_response:
            payload["rejected_agent_response"] = rejected_agent_response
        if original_timestamp:
            payload["original_timestamp"] = original_timestamp
            
        response = requests.post(
            self.ask_url,
            json=payload,
            timeout=self.timeout,
        )
        latency_ms = int((time.time() - start) * 1000)

        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")

        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON response: {exc}") from exc

        return payload, latency_ms

    def _print_result(self, result: Dict, latency_ms: int) -> None:
        print("\n" + "-" * 78)
        print(f"Latency: {latency_ms} ms")

        classification = result.get("classification") or {}
        routing = result.get("routing_details") or {}
        retrieval = result.get("retrieval") or {}

        print("\n[Classifier]")
        print(f"  Domain       : {classification.get('domain', 'N/A')}")
        print(f"  Target Agent : {classification.get('target_agent', 'N/A')}")
        print(f"  Confidence   : {classification.get('confidence', 'N/A')}")
        reasoning = classification.get("reasoning")
        if reasoning:
            print(f"  Reasoning    : {reasoning}")

        print("\n[Routing]")
        print(f"  Final Agent  : {routing.get('final_agent', 'N/A')}")
        print(f"  Hops         : {routing.get('hops', 'N/A')}")

        history = routing.get("routing_history") or []
        for step in history:
            hop = step.get("hop", "?")
            agent_url = step.get("agent_url", "N/A")
            decision = step.get("classification", {})
            is_my_domain = decision.get("is_my_domain", "N/A")
            suggested = decision.get("suggested_domain", "N/A")
            confidence = decision.get("confidence", "N/A")
            print(
                f"  Hop {hop}: url={agent_url}, is_my_domain={is_my_domain}, "
                f"suggested={suggested}, confidence={confidence}"
            )

        print("\n[Retrieval]")
        print(f"  Enabled      : {retrieval.get('enabled', 'N/A')}")
        print(f"  Used         : {retrieval.get('used', 'N/A')}")
        print(f"  Domain       : {retrieval.get('domain', 'N/A')}")
        print(f"  Count        : {retrieval.get('retrieved_count', 'N/A')}")
        print(f"  Injected     : {retrieval.get('injected_count', 0)}")
        print(f"  Top Score    : {retrieval.get('top_score', 'N/A')}")
        print(f"  Strategy     : {retrieval.get('strategy', 'N/A')}")
        injected_examples = retrieval.get("injected_examples") or []
        for idx, item in enumerate(injected_examples, start=1):
            q_preview = str(item.get("question_preview", "")).strip()
            score = item.get("score", "N/A")
            source = item.get("source", "N/A")
            print(f"  Example {idx}  : score={score}, source={source}")
            if q_preview:
                print(f"    Q preview   : {q_preview}")

        print("\n[Final Response]")
        print(f"  Success      : {result.get('success', False)}")
        print(f"  Source       : {result.get('source', 'N/A')}")
        error = result.get("error")
        if error:
            print(f"  Error        : {error}")

        answer = result.get("answer", "")
        print("\nAnswer:")
        print(answer if answer else "(empty)")
        print("-" * 78)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive topic tester for multi-agent system")
    gateway_default = os.getenv("GATEWAY_URL", "http://localhost:10086")
    parser.add_argument(
        "--gateway",
        default=gateway_default,
        help=f"Gateway base URL (default: {gateway_default})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=6,
        help="How many prior turns to include for sub-questions (default: 6, 0 disables)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tester = MultiAgentInteractiveTester(
        gateway_url=args.gateway,
        timeout=args.timeout,
        context_window=args.context_window,
    )
    tester.run()


if __name__ == "__main__":
    main()