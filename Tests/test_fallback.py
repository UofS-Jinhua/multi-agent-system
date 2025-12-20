
import sys
import os
import unittest
from unittest.mock import MagicMock, patch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classifier import QuestionClassifier
from knowledge_base import db, gemini

class TestFallback(unittest.TestCase):
    def setUp(self):
        self.classifier = QuestionClassifier()
        # Mock the classify_and_route method to avoid needing the actual classifier running
        self.classifier.classify_and_route = MagicMock(return_value={
            "domain": "test_domain",
            "target_agent": "TestAgent",
            "target_url": "http://localhost:8000",
            "confidence": 0.9
        })

    @patch('classifier.requests.post')
    @patch('classifier.gemini')
    @patch('classifier.db')
    def test_agent_failure_fallback(self, mock_db, mock_gemini, mock_post):
        # Setup: Agent fails (raises exception)
        mock_post.side_effect = Exception("Connection refused")
        
        # Setup: Gemini succeeds
        mock_gemini.ask.return_value = "Gemini Answer"
        
        # Execute
        result = self.classifier.ask("Test question")
        
        # Verify
        self.assertTrue(result["success"])
        self.assertEqual(result["answer"], "Gemini Answer")
        self.assertEqual(result["source"], "gemini")
        
        # Verify Gemini was called
        mock_gemini.ask.assert_called_once_with("Test question")
        
        # Verify DB save was called
        mock_db.add_entry.assert_called_once()

    @patch('classifier.requests.post')
    @patch('classifier.gemini')
    @patch('classifier.db')
    def test_low_confidence_fallback(self, mock_db, mock_gemini, mock_post):
        # Setup: Low confidence classification
        self.classifier.classify_and_route.return_value = {
            "domain": "unknown",
            "target_agent": "Fallback",
            "target_url": "http://localhost:8000",
            "confidence": 0.2
        }
        
        # Setup: Gemini succeeds
        mock_gemini.ask.return_value = "Gemini Answer Low Conf"
        
        # Execute
        result = self.classifier.ask("Hard question")
        
        # Verify
        self.assertTrue(result["success"])
        self.assertEqual(result["answer"], "Gemini Answer Low Conf")
        
        # Verify Agent was NOT called
        mock_post.assert_not_called()
        
        # Verify Gemini WAS called
        mock_gemini.ask.assert_called_once()

if __name__ == '__main__':
    unittest.main()
