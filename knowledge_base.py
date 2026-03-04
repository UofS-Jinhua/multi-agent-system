"""
Knowledge Base & Fallback System
Handles fallback interactions (local Teacher and Gemini backup)
and stores Q&A pairs for fine-tuning.
"""

import mysql.connector
import requests
import json
import os
import time
from typing import Optional, Dict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Database:
    def __init__(self):
        self.host = os.environ.get("MYSQL_HOST", "localhost")
        self.port = int(os.environ.get("MYSQL_PORT", 3306))
        self.user = os.environ.get("MYSQL_USER", "root")
        self.password = os.environ.get("MYSQL_PASSWORD", "")
        self.database = os.environ.get("MYSQL_DB", "multi_agent_db")
    
    def _get_connection(self):
        return mysql.connector.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database
        )
    
    def add_entry(self, question: str, answer: str, source: str = "gemini"):
        """Add a new Q&A pair to the database"""
        try:
            conn = self._get_connection()
            c = conn.cursor()
            c.execute(
                'INSERT INTO qa_pairs (question, answer, source, timestamp) VALUES (%s, %s, %s, %s)',
                (question, answer, source, time.time())
            )
            conn.commit()
            conn.close()
            print(f"[Database] Stored Q&A pair from {source}")
        except mysql.connector.Error as err:
            print(f"[Database] Error adding entry: {err}")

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
        self.teacher_url = teacher_url or os.environ.get("TEACHER_URL", "http://localhost:8004")
    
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
