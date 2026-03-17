import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classifier import QuestionClassifier
from agent_router import AgentRouter


class TestClassifierPersistence(unittest.TestCase):
    def setUp(self):
        self.classifier = QuestionClassifier()
        self.classifier.classify_and_route = MagicMock(
            return_value={
                "domain": "mathematics",
                "target_agent": "Math-Expert",
                "target_url": "http://localhost:8000",
                "confidence": 0.92,
                "reasoning": "Math question"
            }
        )

    @patch("classifier.db")
    def test_classifier_logs_local_agent_record(self, mock_db):
        self.classifier.router.ask_with_routing = MagicMock(
            return_value={
                "answer": "x=2",
                "success": True,
                "source": "local_agent",
                "routing": {"final_agent": "Math-Expert", "hops": 0}
            }
        )

        result = self.classifier.ask("Solve x+1=3")

        self.assertTrue(result["success"])
        self.assertEqual(result["source"], "local_agent")
        self.classifier.router.ask_with_routing.assert_called_once()
        mock_db.add_record.assert_called_once()

        payload = mock_db.add_record.call_args[0][0]
        self.assertEqual(payload["response"]["source"], "local_agent")
        self.assertEqual(payload["classification"]["domain"], "mathematics")

    @patch("classifier.db")
    def test_classifier_logs_teacher_record(self, mock_db):
        self.classifier.router.ask_with_routing = MagicMock(
            return_value={
                "answer": "Teacher answer",
                "success": True,
                "source": "teacher",
                "routing": {"final_agent": "Math-Expert", "hops": 1}
            }
        )

        result = self.classifier.ask("Hard question")

        self.assertTrue(result["success"])
        self.assertEqual(result["source"], "teacher")
        payload = mock_db.add_record.call_args[0][0]
        self.assertEqual(payload["response"]["source"], "teacher")


class TestRouterFallbackOrder(unittest.TestCase):
    def setUp(self):
        self.router = AgentRouter()
        self.router.register_agent(
            name="Math-Expert",
            url="http://localhost:8000",
            domain="mathematics",
            description="Math"
        )

    @patch("agent_router.db")
    @patch("agent_router.gemini")
    @patch("agent_router.teacher")
    @patch("agent_router.requests.post")
    def test_teacher_fallback_runs_before_gemini(self, mock_post, mock_teacher, mock_gemini, mock_db):
        mock_post.side_effect = Exception("agent down")
        mock_teacher.ask.return_value = "Teacher fallback answer"
        mock_gemini.ask.return_value = None

        result = self.router.ask_with_routing("Test question", "http://localhost:8000", log_response=True)

        self.assertTrue(result["success"])
        self.assertEqual(result["source"], "teacher")
        mock_teacher.ask.assert_called_once_with("Test question")
        mock_gemini.ask.assert_not_called()
        mock_db.add_record.assert_called_once()
        payload = mock_db.add_record.call_args[0][0]
        self.assertEqual(payload["response"]["source"], "teacher")

    @patch("agent_router.db")
    @patch("agent_router.gemini")
    @patch("agent_router.teacher")
    @patch("agent_router.requests.post")
    def test_gemini_fallback_after_teacher_failure(self, mock_post, mock_teacher, mock_gemini, mock_db):
        mock_post.side_effect = Exception("agent down")
        mock_teacher.ask.return_value = None
        mock_gemini.ask.return_value = "Gemini fallback answer"

        result = self.router.ask_with_routing("Test question", "http://localhost:8000", log_response=True)

        self.assertTrue(result["success"])
        self.assertEqual(result["source"], "gemini")
        mock_teacher.ask.assert_called_once_with("Test question")
        mock_gemini.ask.assert_called_once_with("Test question")
        mock_db.add_record.assert_called_once()
        payload = mock_db.add_record.call_args[0][0]
        self.assertEqual(payload["response"]["source"], "gemini")


if __name__ == "__main__":
    unittest.main()
