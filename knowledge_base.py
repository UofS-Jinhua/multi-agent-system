"""
Knowledge Base & Fallback System
Handles fallback interactions (local Teacher and Gemini backup)
and stores Q&A pairs for fine-tuning.
"""

import requests
import json
import os
import time
import threading
from datetime import datetime, timezone
from typing import Optional, Dict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Database:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, "User_Data")
        self._write_lock = threading.Lock()
        self._source_file_map = {
            "local_agent": "agent_responses.jsonl",
            "teacher": "teacher_responses.jsonl",
            "gemini": "gemini_responses.jsonl"
        }
        os.makedirs(self.data_dir, exist_ok=True)

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _normalize_source(self, source: str) -> str:
        source_l = (source or "local_agent").lower()
        if "teacher" in source_l:
            return "teacher"
        if "gemini" in source_l:
            return "gemini"
        return "local_agent"

    def _get_path_for_source(self, source: str, is_preference: bool = False) -> str:
        if is_preference:
            return os.path.join(self.data_dir, "preference_data.jsonl")
        normalized = self._normalize_source(source)
        filename = self._source_file_map[normalized]
        return os.path.join(self.data_dir, filename)

    def add_record(self, record: Dict) -> bool:
        """Append a JSONL record into a source-specific file."""
        source = self._normalize_source(record.get("response", {}).get("source", "local_agent"))
        record.setdefault("metadata", {})
        is_preference = record["metadata"].get("forced_teacher", False)
        record["metadata"].setdefault("logged_at", self._now_iso())
        record["metadata"].setdefault("version", "1.0")
        record.setdefault("response", {})
        record["response"]["source"] = source

        file_path = self._get_path_for_source(source, is_preference=is_preference)
        try:
            with self._write_lock:
                with open(file_path, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[Storage] Stored JSONL record in {os.path.basename(file_path)}")
            return True
        except Exception as err:
            print(f"[Storage] Error writing JSONL record: {err}")
            return False

    def add_entry(self, question: str, answer: str, source: str = "gemini", extra: Optional[Dict] = None):
        """Compatibility method for older call sites; writes minimal JSONL record."""
        record = {
            "metadata": {
                "timestamp": self._now_iso(),
                "legacy_mode": True
            },
            "input": {
                "question": question
            },
            "classification": {},
            "routing": {},
            "response": {
                "answer": answer,
                "success": bool(answer),
                "source": source
            },
            "diagnostics": {
                "stored_via": "add_entry"
            }
        }
        if extra:
            record["diagnostics"]["extra"] = extra
        return self.add_record(record)

class GeminiClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        self.api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent"
    
    def ask(self, question: str) -> Optional[str]:
        """Ask Gemini a question"""
        if not self.api_key:
            print("[Gemini] No API key provided. Set GOOGLE_API_KEY environment variable.")
            return None
            
        try:
            print(f"[Gemini] Sending question to Google Gemini...")
            headers = {"Content-Type": "application/json"}
            data = {
                "contents": [{
                    "parts": [{"text": question}]
                }]
            }
            
            response = requests.post(
                f"{self.api_url}?key={self.api_key}",
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                try:
                    answer = result["candidates"][0]["content"]["parts"][0]["text"]
                    return answer
                except (KeyError, IndexError):
                    print(f"[Gemini] Unexpected response format: {result}")
                    return None
            else:
                print(f"[Gemini] Error {response.status_code}: {response.text}")
                return None
                
        except Exception as e:
            print(f"[Gemini] Request failed: {e}")
            return None

class TeacherClient:
    def __init__(self, teacher_url: Optional[str] = None):
        self.teacher_url = teacher_url or os.environ.get("AGENT_TEACHER_URL", "http://localhost:8004")
    
    def ask(self, question: str) -> Optional[str]:
        """Ask the local Teacher model (Qwen 30B) a question"""
        try:
            print(f"[Teacher] Sending question to local teacher model at {self.teacher_url}...")
            response = requests.post(
                f"{self.teacher_url}/v1/chat/completions",
                json={
                    "model": "teacher",
                    "messages": [
                        {"role": "user", "content": question}
                    ],
                    "max_tokens": 1024,
                    "temperature": 0.6
                },
                timeout=90
            )

            if response.status_code == 200:
                result = response.json()
                try:
                    answer = result["choices"][0]["message"]["content"]
                    return answer
                except (KeyError, IndexError):
                    print(f"[Teacher] Unexpected response format: {result}")
                    return None

            print(f"[Teacher] Error {response.status_code}: {response.text}")
            return None

        except Exception as e:
            print(f"[Teacher] Request failed: {e}")
            return None

# Global instances
db = Database()
gemini = GeminiClient()
teacher = TeacherClient()
