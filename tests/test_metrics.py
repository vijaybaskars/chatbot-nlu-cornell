"""
Unit tests for src/training/metrics.py

Tests all metric calculations to ensure correctness:
- Perplexity
- BLEU scores (1-4 gram)
- Token and sequence accuracy
- Diversity metrics
- Metric aggregation
"""

import pytest
import torch
import math
from src.training.metrics import MetricsCalculator, format_metrics


class TestPerplexity:
    """Test perplexity calculation."""
    
    def test_zero_loss(self):
        """Perfect prediction → perplexity = 1.0"""
        ppl = MetricsCalculator.calculate_perplexity(0.0)
        assert ppl == 1.0
    
    def test_unit_loss(self):
        """Loss = 1.0 → perplexity = e"""
        ppl = MetricsCalculator.calculate_perplexity(1.0)
        assert pytest.approx(ppl, 0.01) == math.e
    
    def test_high_loss(self):
        """High loss → high perplexity"""
        ppl = MetricsCalculator.calculate_perplexity(4.605)  # log(100)
        assert pytest.approx(ppl, 1.0) == 100.0
    
    def test_very_high_loss(self):
        """Very high loss is capped for numerical stability"""
        ppl = MetricsCalculator.calculate_perplexity(200.0)
        assert ppl < float('inf')
        assert ppl == math.exp(100.0)  # Capped at 100
    
    def test_negative_loss(self):
        """Negative loss → perplexity < 1"""
        ppl = MetricsCalculator.calculate_perplexity(-1.0)
        assert ppl < 1.0
        assert pytest.approx(ppl, 0.01) == math.exp(-1.0)


class TestBLEU:
    """Test BLEU score calculation."""
    
    def test_perfect_match(self):
        """Perfect match → BLEU = 1.0 for all n-grams"""
        refs = [["the", "cat", "sat", "on", "mat"]]
        hyps = [["the", "cat", "sat", "on", "mat"]]
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        assert scores['bleu-1'] == 1.0
        assert scores['bleu-2'] == 1.0
        assert scores['bleu-3'] == 1.0
        assert scores['bleu-4'] == 1.0
        assert scores['bleu'] == 1.0
    
    def test_no_match(self):
        """No overlap → BLEU = 0.0"""
        refs = [["the", "cat", "sat"]]
        hyps = [["dog", "ran", "fast"]]
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        assert scores['bleu-1'] == 0.0
        assert scores['bleu'] == 0.0
    
    def test_partial_match(self):
        """Partial overlap → 0 < BLEU < 1"""
        refs = [["the", "cat", "sat"]]
        hyps = [["the", "dog", "sat"]]
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        # 2/3 unigrams match
        assert pytest.approx(scores['bleu-1'], 0.01) == 2/3
        # Bigrams: ("the","dog"),("dog","sat") vs ("the","cat"),("cat","sat") = 0 matches
        assert scores['bleu-2'] == 0.0
        # Overall BLEU should still be > 0 since we use only non-zero precisions
        assert scores['bleu'] > 0.0
    
    def test_multiple_references(self):
        """Multiple sentence pairs"""
        refs = [
            ["hello", "world"],
            ["how", "are", "you"]
        ]
        hyps = [
            ["hello", "there"],
            ["how", "are", "you"]
        ]
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        # Should handle multiple pairs correctly
        assert scores['bleu-1'] > 0.5  # Most tokens match
        # With improved BLEU handling, should get non-zero score
        assert scores['bleu'] > 0.0
    
    def test_brevity_penalty_short_hypothesis(self):
        """Short hypothesis → brevity penalty < 1"""
        refs = [["the", "cat", "sat", "on", "the", "mat"]]
        hyps = [["the", "cat"]]  # Too short
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        # Precision might be high, but brevity penalty reduces BLEU
        assert scores['bleu'] < scores['bleu-1']
    
    def test_brevity_penalty_long_hypothesis(self):
        """Long hypothesis → no penalty (BP = 1)"""
        refs = [["the", "cat"]]
        hyps = [["the", "cat", "sat", "on", "mat"]]  # Longer than ref
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        # No brevity penalty (hypothesis is longer)
        assert scores['bleu-1'] == 0.4  # 2/5 tokens match
    
    def test_empty_sequences(self):
        """Empty sequences → BLEU = 0"""
        refs = [[]]
        hyps = [[]]
        scores = MetricsCalculator.calculate_bleu(refs, hyps)
        
        assert scores['bleu'] == 0.0
    
    def test_mismatched_lengths(self):
        """Different number of refs and hyps → error"""
        refs = [["hello", "world"]]
        hyps = [["hello", "there"], ["extra", "sequence"]]
        
        with pytest.raises(ValueError):
            MetricsCalculator.calculate_bleu(refs, hyps)
    
    def test_custom_weights(self):
        """Custom n-gram weights"""
        refs = [["the", "cat", "sat"]]
        hyps = [["the", "cat", "sat"]]
        
        # Weight only unigrams (with our improved handling, this should work)
        scores = MetricsCalculator.calculate_bleu(
            refs, hyps, max_n=4, weights=(1.0, 0.0, 0.0, 0.0)
        )
        # With perfect match and only unigram weight, BLEU should be 1.0
        assert scores['bleu'] == 1.0  # Perfect unigram match


class TestAccuracy:
    """Test accuracy calculations."""
    
    def test_perfect_accuracy(self):
        """All predictions correct → 100% accuracy"""
        preds = torch.tensor([[1, 2, 3, 4]])
        targs = torch.tensor([[1, 2, 3, 4]])
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        assert acc['token_accuracy'] == 1.0
        assert acc['sequence_accuracy'] == 1.0
        assert acc['correct_tokens'] == 4
        assert acc['total_tokens'] == 4
    
    def test_zero_accuracy(self):
        """All predictions wrong → 0% accuracy"""
        preds = torch.tensor([[1, 2, 3, 4]])
        targs = torch.tensor([[5, 6, 7, 8]])
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        assert acc['token_accuracy'] == 0.0
        assert acc['sequence_accuracy'] == 0.0
    
    def test_partial_accuracy(self):
        """Some predictions correct"""
        preds = torch.tensor([[1, 2, 3, 4]])
        targs = torch.tensor([[1, 2, 9, 4]])  # 3/4 correct
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        assert acc['token_accuracy'] == 0.75
        assert acc['sequence_accuracy'] == 0.0  # Not perfect
    
    def test_padding_ignored(self):
        """Padding tokens are ignored in accuracy"""
        preds = torch.tensor([[1, 2, 3, 0, 0]])
        targs = torch.tensor([[1, 2, 3, 0, 0]])
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        # Only 3 non-padding tokens
        assert acc['total_tokens'] == 3
        assert acc['correct_tokens'] == 3
        assert acc['token_accuracy'] == 1.0
    
    def test_padding_mismatch_ignored(self):
        """Wrong predictions on padding don't affect accuracy"""
        preds = torch.tensor([[1, 2, 3, 9, 9]])  # Wrong padding
        targs = torch.tensor([[1, 2, 3, 0, 0]])  # Correct padding
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        # Only 3 non-padding tokens counted
        assert acc['total_tokens'] == 3
        assert acc['token_accuracy'] == 1.0
    
    def test_batch_accuracy(self):
        """Multiple sequences in batch"""
        preds = torch.tensor([
            [1, 2, 3, 0],
            [4, 5, 6, 0],
            [7, 8, 9, 0]
        ])
        targs = torch.tensor([
            [1, 2, 3, 0],  # Perfect: 3/3 correct
            [4, 5, 9, 0],  # Partial: 2/3 correct
            [9, 9, 9, 0]   # Partial: 1/3 correct (last token matches)
        ])
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        # Total: 6/9 tokens correct (not 5/9)
        assert acc['token_accuracy'] == pytest.approx(6/9, 0.01)
        # Only 1/3 sequences perfect
        assert acc['sequence_accuracy'] == pytest.approx(1/3, 0.01)
        assert acc['correct_sequences'] == 1
        assert acc['total_sequences'] == 3
    
    def test_flattened_tensors(self):
        """Works with flattened tensors (no sequence dimension)"""
        preds = torch.tensor([1, 2, 3, 4, 5])
        targs = torch.tensor([1, 2, 9, 4, 5])  # 4/5 correct
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        assert acc['token_accuracy'] == 0.8
        assert acc['sequence_accuracy'] == 0.0  # Can't calculate for flat
        assert acc['total_sequences'] == 0
    
    def test_all_padding(self):
        """All padding → accuracy is 0 (no valid tokens)"""
        preds = torch.tensor([[0, 0, 0]])
        targs = torch.tensor([[0, 0, 0]])
        
        acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
        
        assert acc['total_tokens'] == 0
        assert acc['token_accuracy'] == 0.0


class TestDiversity:
    """Test diversity metrics."""
    
    def test_high_diversity(self):
        """All unique tokens → high diversity"""
        seqs = [
            ["a", "b", "c"],
            ["d", "e", "f"],
            ["g", "h", "i"]
        ]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        
        assert metrics['distinct-1'] == 1.0  # All tokens unique
        assert metrics['vocab_usage'] == 9
    
    def test_low_diversity(self):
        """Repeated tokens → low diversity"""
        seqs = [
            ["hello", "hello", "hello"],
            ["hello", "hello", "hello"]
        ]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        
        assert metrics['distinct-1'] == pytest.approx(1/6, 0.01)  # 1 unique / 6 total
        assert metrics['vocab_usage'] == 1
    
    def test_medium_diversity(self):
        """Some repetition"""
        seqs = [
            ["hello", "world"],
            ["hello", "there"],
            ["hi", "there"]
        ]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        
        # 4 unique tokens out of 6 total
        assert metrics['distinct-1'] == pytest.approx(4/6, 0.01)
        assert metrics['vocab_usage'] == 4
    
    def test_bigram_diversity(self):
        """Test distinct-2 (bigram diversity)"""
        seqs = [
            ["a", "b", "c"],
            ["a", "b", "d"]  # Shares "a b" bigram
        ]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        
        # Total bigrams: 4
        # Unique bigrams: 3 (a-b, b-c, b-d)
        assert metrics['distinct-2'] == 0.75
    
    def test_average_length(self):
        """Average sequence length"""
        seqs = [
            ["a"],
            ["b", "c"],
            ["d", "e", "f"]
        ]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        
        assert metrics['avg_length'] == 2.0  # (1 + 2 + 3) / 3
    
    def test_entropy(self):
        """Token entropy (information content)"""
        # Uniform distribution → maximum entropy
        seqs = [["a"], ["b"], ["c"], ["d"]]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        assert metrics['entropy'] == 2.0  # log2(4) = 2
        
        # Skewed distribution → lower entropy
        seqs = [["a"], ["a"], ["a"], ["b"]]
        metrics_skewed = MetricsCalculator.calculate_diversity_metrics(seqs)
        assert metrics_skewed['entropy'] < metrics['entropy']
    
    def test_empty_sequences(self):
        """Empty input → zero metrics"""
        metrics = MetricsCalculator.calculate_diversity_metrics([])
        
        assert metrics['distinct-1'] == 0.0
        assert metrics['distinct-2'] == 0.0
        assert metrics['entropy'] == 0.0
        assert metrics['avg_length'] == 0.0
        assert metrics['vocab_usage'] == 0
    
    def test_single_token_sequences(self):
        """Single tokens → no bigrams"""
        seqs = [["a"], ["b"], ["c"]]
        metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
        
        assert metrics['distinct-1'] == 1.0
        assert metrics['distinct-2'] == 0.0  # No bigrams possible
        assert metrics['vocab_usage'] == 3


class TestAggregation:
    """Test metric aggregation."""
    
    def test_simple_aggregation(self):
        """Aggregate multiple metric dictionaries"""
        metrics_list = [
            {'loss': 2.0, 'accuracy': 0.8},
            {'loss': 3.0, 'accuracy': 0.9},
            {'loss': 4.0, 'accuracy': 0.7}
        ]
        
        agg = MetricsCalculator.aggregate_metrics(metrics_list)
        
        assert agg['loss'] == 3.0  # Mean: (2+3+4)/3
        assert agg['accuracy'] == pytest.approx(0.8, 0.01)  # Mean: (0.8+0.9+0.7)/3
    
    def test_missing_keys(self):
        """Handle missing keys in some dictionaries"""
        metrics_list = [
            {'loss': 2.0, 'accuracy': 0.8},
            {'loss': 3.0},  # Missing accuracy
            {'loss': 4.0, 'accuracy': 0.9}
        ]
        
        agg = MetricsCalculator.aggregate_metrics(metrics_list)
        
        assert agg['loss'] == 3.0  # All 3 values
        assert agg['accuracy'] == pytest.approx(0.85, 0.01)  # Only 2 values: (0.8+0.9)/2
    
    def test_empty_list(self):
        """Empty metrics list → empty result"""
        agg = MetricsCalculator.aggregate_metrics([])
        assert agg == {}
    
    def test_single_metric(self):
        """Single metric dict → same as input"""
        metrics_list = [{'loss': 2.5, 'bleu': 0.3}]
        agg = MetricsCalculator.aggregate_metrics(metrics_list)
        
        assert agg == {'loss': 2.5, 'bleu': 0.3}


class TestFormatting:
    """Test metrics formatting."""
    
    def test_basic_formatting(self):
        """Format simple metrics"""
        metrics = {'loss': 2.3456, 'accuracy': 0.8765}
        formatted = format_metrics(metrics, precision=2)
        
        assert "Loss: 2.35" in formatted
        assert "Accuracy: 0.88" in formatted
    
    def test_underscore_replacement(self):
        """Underscores replaced with spaces"""
        metrics = {'token_accuracy': 0.75}
        formatted = format_metrics(metrics, precision=2)
        
        assert "Token Accuracy" in formatted
    
    def test_hyphen_replacement(self):
        """Hyphens replaced with spaces"""
        metrics = {'bleu-4': 0.1234}
        formatted = format_metrics(metrics, precision=2)
        
        assert "Bleu 4" in formatted
    
    def test_scientific_notation(self):
        """Very small numbers use scientific notation"""
        metrics = {'very_small': 0.00001}
        formatted = format_metrics(metrics, precision=2)
        
        assert "1.00e-05" in formatted or "1.0e-05" in formatted
    
    def test_integer_values(self):
        """Integer values formatted as-is"""
        metrics = {'count': 100}
        formatted = format_metrics(metrics, precision=2)
        
        assert "Count: 100" in formatted
    
    def test_sorted_output(self):
        """Metrics sorted by key"""
        metrics = {'z_metric': 1.0, 'a_metric': 2.0}
        formatted = format_metrics(metrics)
        
        # 'a' should come before 'z'
        a_pos = formatted.index('A Metric')
        z_pos = formatted.index('Z Metric')
        assert a_pos < z_pos


class TestNgramExtraction:
    """Test n-gram extraction helper."""
    
    def test_unigrams(self):
        """Extract unigrams (n=1)"""
        tokens = ["the", "cat", "sat"]
        ngrams = MetricsCalculator._get_ngrams(tokens, 1)
        
        assert len(ngrams) == 3
        assert ngrams[("the",)] == 1
        assert ngrams[("cat",)] == 1
        assert ngrams[("sat",)] == 1
    
    def test_bigrams(self):
        """Extract bigrams (n=2)"""
        tokens = ["the", "cat", "sat"]
        ngrams = MetricsCalculator._get_ngrams(tokens, 2)
        
        assert len(ngrams) == 2
        assert ngrams[("the", "cat")] == 1
        assert ngrams[("cat", "sat")] == 1
    
    def test_trigrams(self):
        """Extract trigrams (n=3)"""
        tokens = ["the", "cat", "sat", "mat"]
        ngrams = MetricsCalculator._get_ngrams(tokens, 3)
        
        assert len(ngrams) == 2
        assert ngrams[("the", "cat", "sat")] == 1
        assert ngrams[("cat", "sat", "mat")] == 1
    
    def test_repeated_ngrams(self):
        """Count repeated n-grams"""
        tokens = ["a", "b", "a", "b"]
        ngrams = MetricsCalculator._get_ngrams(tokens, 2)
        
        assert ngrams[("a", "b")] == 2  # Appears twice
        assert ngrams[("b", "a")] == 1
    
    def test_short_sequence(self):
        """Sequence shorter than n → empty result"""
        tokens = ["a", "b"]
        ngrams = MetricsCalculator._get_ngrams(tokens, 5)
        
        assert len(ngrams) == 0


if __name__ == "__main__":
    """
    Run tests with: python -m pytest tests/test_metrics.py -v
    Or: python -m tests.test_metrics (for self-test)
    """
    pytest.main([__file__, "-v", "--tb=short"])
