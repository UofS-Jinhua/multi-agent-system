import json
import os
import re
from collections import Counter
from typing import Dict, List

WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


class DomainMemoryRetriever:
    """Retrieve similar historical Q/A records from User_Data JSONL logs."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self._cache: List[Dict] = []
        self._fingerprint: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        return [t.lower() for t in WORD_RE.findall(text or "")]

    def _infer_domain(self, record: Dict) -> str:
        domain = (record.get("classification") or {}).get("domain")
        if isinstance(domain, str) and domain.strip():
            return domain.strip().lower()

        routing = record.get("routing") or {}
        final_agent = str(routing.get("final_agent", "")).lower()
        if "math" in final_agent:
            return "mathematics"
        if "physics" in final_agent:
            return "physics"

        reasoning_blob = json.dumps(record.get("classification") or {}).lower()
        if "math" in reasoning_blob:
            return "mathematics"
        if "physics" in reasoning_blob:
            return "physics"

        return "general"

    def _collect_files(self) -> List[str]:
        if not os.path.exists(self.data_dir):
            return []
        return [
            os.path.join(self.data_dir, name)
            for name in os.listdir(self.data_dir)
            if name.endswith(".jsonl")
        ]

    def _refresh_cache_if_needed(self):
        files = self._collect_files()
        new_fingerprint = {}
        for path in files:
            try:
                new_fingerprint[path] = os.path.getmtime(path)
            except OSError:
                continue

        if new_fingerprint == self._fingerprint:
            return

        rows = []
        for path in files:
            source = "local_agent"
            if "teacher" in os.path.basename(path).lower():
                source = "teacher"
            elif "gemini" in os.path.basename(path).lower():
                source = "gemini"

            try:
                with open(path, "r", encoding="utf-8") as fp:
                    for line in fp:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        response = record.get("response") or {}
                        answer = str(response.get("answer", "")).strip()
                        success = bool(response.get("success", False))
                        question = str((record.get("input") or {}).get("question", "")).strip()
                        if not (success and question and answer):
                            continue

                        rows.append(
                            {
                                "question": question,
                                "answer": answer,
                                "source": response.get("source", source),
                                "domain": self._infer_domain(record),
                                "logged_at": (record.get("metadata") or {}).get("logged_at")
                                or (record.get("metadata") or {}).get("timestamp"),
                            }
                        )
            except OSError:
                continue

        self._cache = rows
        self._fingerprint = new_fingerprint

    def _score(self, q1: str, q2: str) -> float:
        t1 = self._tokenize(q1)
        t2 = self._tokenize(q2)
        if not t1 or not t2:
            return 0.0

        c1 = Counter(t1)
        c2 = Counter(t2)
        intersection = sum(min(c1[k], c2[k]) for k in c1.keys() & c2.keys())
        if intersection == 0:
            return 0.0

        precision = intersection / max(1, sum(c2.values()))
        recall = intersection / max(1, sum(c1.values()))
        return 2 * precision * recall / max(1e-9, precision + recall)

    def search(self, question: str, domain: str, top_k: int = 3) -> List[Dict]:
        self._refresh_cache_if_needed()

        domain = (domain or "").lower()
        candidates = [row for row in self._cache if row.get("domain") == domain]
        scored = []
        for row in candidates:
            score = self._score(question, row["question"])
            if score <= 0:
                continue
            scored.append({**row, "score": score})

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]
