"""
Unit tests for preprocessing module
"""
import unittest
from collections import Counter

from src.data.preprocessing import (
    TextPreprocessor,
    Vocabulary,
    filter_pairs
)


class TestTextPreprocessor(unittest.TestCase):
    """Test TextPreprocessor class"""
    
    def setUp(self):
        self.preprocessor = TextPreprocessor(lowercase=True)
    
    def test_clean_text(self):
        text = "  Hello   World!  "
        cleaned = self.preprocessor.clean_text(text)
        self.assertEqual(cleaned, "hello world!")
    
    def test_tokenize(self):
        text = "Hello, how are you?"
        tokens = self.preprocessor.tokenize(text)
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        self.assertIn("hello", tokens)


class TestVocabulary(unittest.TestCase):
    """Test Vocabulary class"""
    
    def setUp(self):
        self.vocab = Vocabulary()
    
    def test_special_tokens(self):
        self.assertEqual(self.vocab.pad_idx, 0)
        self.assertEqual(self.vocab.sos_idx, 1)
        self.assertEqual(self.vocab.eos_idx, 2)
        self.assertEqual(self.vocab.unk_idx, 3)
    
    def test_add_sentence(self):
        sentence = ["hello", "world"]
        self.vocab.add_sentence(sentence)
        self.assertIn("hello", self.vocab.word2idx)
        self.assertIn("world", self.vocab.word2idx)
    
    def test_build_from_sentences(self):
        sentences = [["hello", "world"], ["hello", "test"], ["foo", "bar"]]
        self.vocab.build_from_sentences(sentences)
        self.assertIn("hello", self.vocab.word2idx)
        self.assertIn("world", self.vocab.word2idx)
        self.assertEqual(self.vocab.word2count["hello"], 2)
    
    def test_encode_decode(self):
        sentences = [["hello", "world"], ["foo", "bar"]]
        self.vocab.build_from_sentences(sentences)
        
        encoded = self.vocab.encode(["hello", "world"], add_sos=True, add_eos=True)
        self.assertEqual(encoded[0], self.vocab.sos_idx)
        self.assertEqual(encoded[-1], self.vocab.eos_idx)
        
        decoded = self.vocab.decode(encoded, remove_special=True)
        self.assertEqual(decoded, ["hello", "world"])
    
    def test_unknown_token(self):
        sentences = [["hello", "world"]]
        self.vocab.build_from_sentences(sentences, max_size=1)
        
        # Only "hello" or "world" should be in vocab due to max_size=1
        encoded = self.vocab.encode(["hello", "unknown"])
        # Check that unknown words map to unk_idx
        self.assertIn(self.vocab.unk_idx, encoded)
    
    def test_min_freq_filter(self):
        sentences = [["rare"], ["common", "common", "common"]]
        self.vocab.build_from_sentences(sentences, min_freq=2)
        # "rare" appears only once, should not be in vocab
        self.assertNotIn("rare", self.vocab.word2idx)
        # "common" appears 3 times, should be in vocab
        self.assertIn("common", self.vocab.word2idx)


class TestFilterPairs(unittest.TestCase):
    """Test pair filtering"""
    
    def test_filter_by_length(self):
        pairs = [
            (["a", "b"], ["c", "d"]),  # Keep
            (["a"] * 25, ["b"]),  # Too long
            (["a"], ["b"] * 25),  # Too long
            (["a", "b", "c"], ["d", "e", "f"]),  # Keep
        ]
        
        filtered = filter_pairs(pairs, min_length=2, max_length=20)
        self.assertEqual(len(filtered), 2)
    
    def test_filter_min_length(self):
        pairs = [
            (["a"], ["b"]),  # Too short
            (["a", "b"], ["c"]),  # Input ok, output too short
            (["a", "b"], ["c", "d"]),  # Keep
        ]
        
        filtered = filter_pairs(pairs, min_length=2, max_length=20)
        self.assertEqual(len(filtered), 1)


if __name__ == "__main__":
    unittest.main()
