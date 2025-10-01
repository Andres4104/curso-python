"""Pruebas unitarias para emotion_predictor."""
import unittest
from unittest.mock import patch
from emotion_detector import emotion_predictor


class TestEmotionPredictor(unittest.TestCase):
    def test_empty_text_raises(self):
        with self.assertRaises(ValueError):
            emotion_predictor("   ")

    def test_format_of_output(self):
        res = emotion_predictor("I am very happy today")
        self.assertIsInstance(res, dict)
        self.assertIn("text", res)
        self.assertIn("emotions", res)
        self.assertIn("dominant_emotion", res)
        self.assertIsInstance(res["emotions"], dict)

    @patch("emotion_detector.detector._call_watson_emotion")
    def test_with_mocked_watson(self, mocked_call):
        mocked_call.return_value = {"joy": 0.7, "sadness": 0.1, "neutral": 0.2}
        res = emotion_predictor("any text triggers mock")
        self.assertEqual(res["dominant_emotion"], "joy")
        self.assertAlmostEqual(res["emotions"]["joy"], 0.7)


if __name__ == "__main__":
    unittest.main()
