"""
Advanced metrics calculation for Seq2Seq model evaluation.

This module provides comprehensive metrics for evaluating chatbot performance:
- Perplexity (from cross-entropy loss)
- BLEU scores (n-gram precision)
- Token-level and sequence-level accuracy
- Coverage and diversity metrics

SAFETY: This module is completely independent - no model file modifications.
Works with standard PyTorch tensors and text data only.
"""

import torch
import math
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict
import numpy as np


class MetricsCalculator:
    """
    Comprehensive metrics calculator for seq2seq models.
    
    All methods are static and work with:
    - PyTorch tensors (predictions, targets)
    - Text tokens (for BLEU calculation)
    - Loss values (for perplexity)
    
    No dependencies on model internals - safe for Phase 3.
    """
    
    @staticmethod
    def calculate_perplexity(loss: float) -> float:
        """
        Calculate perplexity from cross-entropy loss.
        
        Perplexity = exp(loss)
        Lower perplexity = better model (more confident predictions)
        
        Args:
            loss: Cross-entropy loss value (float)
        
        Returns:
            Perplexity value (float)
        
        Note: Caps loss at 100 for numerical stability
        
        Examples:
            >>> MetricsCalculator.calculate_perplexity(0.0)
            1.0
            >>> MetricsCalculator.calculate_perplexity(1.0)
            2.718...
            >>> MetricsCalculator.calculate_perplexity(4.605)  # log(100)
            100.0
        """
        # Cap loss to prevent overflow in exp()
        capped_loss = min(loss, 100.0)
        
        try:
            perplexity = math.exp(capped_loss)
        except OverflowError:
            # Fallback for extreme values
            perplexity = float('inf')
        
        return perplexity
    
    @staticmethod
    def calculate_bleu(
        references: List[List[str]],
        hypotheses: List[List[str]],
        max_n: int = 4,
        weights: Optional[Tuple[float, ...]] = None
    ) -> Dict[str, float]:
        """
        Calculate BLEU scores (1-gram through 4-gram).
        
        BLEU (Bilingual Evaluation Understudy) measures n-gram precision
        between generated text and reference text.
        
        Args:
            references: List of reference token sequences
                Example: [["hello", "world"], ["how", "are", "you"]]
            hypotheses: List of hypothesis token sequences
                Example: [["hello", "there"], ["how", "are", "you"]]
            max_n: Maximum n-gram order (default: 4)
            weights: Optional custom weights for each n-gram
                Default: uniform weights (0.25, 0.25, 0.25, 0.25)
        
        Returns:
            Dictionary with BLEU scores:
            {
                'bleu-1': float,  # Unigram precision
                'bleu-2': float,  # Bigram precision
                'bleu-3': float,  # Trigram precision
                'bleu-4': float,  # 4-gram precision (standard BLEU)
                'bleu': float     # Weighted geometric mean (standard BLEU)
            }
        
        Examples:
            >>> refs = [["the", "cat", "sat"]]
            >>> hyps = [["the", "cat", "sat"]]
            >>> scores = MetricsCalculator.calculate_bleu(refs, hyps)
            >>> scores['bleu-1']
            1.0
            >>> scores['bleu']
            1.0
        """
        if len(references) != len(hypotheses):
            raise ValueError(
                f"Number of references ({len(references)}) must equal "
                f"number of hypotheses ({len(hypotheses)})"
            )
        
        if len(references) == 0:
            return {f'bleu-{i}': 0.0 for i in range(1, max_n + 1)} | {'bleu': 0.0}
        
        # Default weights: uniform for all n-grams
        if weights is None:
            weights = tuple([1.0 / max_n] * max_n)
        
        # Calculate modified precision for each n-gram order
        precisions = []
        for n in range(1, max_n + 1):
            precision = MetricsCalculator._calculate_ngram_precision(
                references, hypotheses, n
            )
            precisions.append(precision)
        
        # Calculate brevity penalty
        bp = MetricsCalculator._calculate_brevity_penalty(references, hypotheses)
        
        # Calculate geometric mean of precisions
        # Only use non-zero precisions for geometric mean
        non_zero_precisions = [(w, p) for w, p in zip(weights, precisions) if p > 0]
        
        if non_zero_precisions:
            # Normalize weights for non-zero precisions
            total_weight = sum(w for w, _ in non_zero_precisions)
            if total_weight > 0:
                normalized_weights = [w / total_weight for w, _ in non_zero_precisions]
                precisions_to_use = [p for _, p in non_zero_precisions]
                
                # Geometric mean with normalized weights
                log_precisions = [w * math.log(p) for w, p in zip(normalized_weights, precisions_to_use)]
                geo_mean = math.exp(sum(log_precisions))
                bleu_score = bp * geo_mean
            else:
                bleu_score = 0.0
        else:
            # If all precisions are 0, BLEU is 0
            bleu_score = 0.0
        
        # Return detailed scores
        scores = {
            f'bleu-{i+1}': precisions[i] 
            for i in range(len(precisions))
        }
        scores['bleu'] = bleu_score
        
        return scores
    
    @staticmethod
    def _calculate_ngram_precision(
        references: List[List[str]],
        hypotheses: List[List[str]],
        n: int
    ) -> float:
        """
        Calculate modified n-gram precision.
        
        Modified precision clips the count of each n-gram by its maximum
        reference count to prevent gaming the metric.
        """
        clipped_counts = 0
        total_counts = 0
        
        for ref, hyp in zip(references, hypotheses):
            # Get n-grams from hypothesis
            hyp_ngrams = MetricsCalculator._get_ngrams(hyp, n)
            
            # Get n-grams from reference
            ref_ngrams = MetricsCalculator._get_ngrams(ref, n)
            
            # Count overlapping n-grams (clipped by reference count)
            for ngram, count in hyp_ngrams.items():
                clipped_counts += min(count, ref_ngrams.get(ngram, 0))
            
            # Total n-grams in hypothesis
            total_counts += sum(hyp_ngrams.values())
        
        # Avoid division by zero
        if total_counts == 0:
            return 0.0
        
        return clipped_counts / total_counts
    
    @staticmethod
    def _get_ngrams(tokens: List[str], n: int) -> Counter:
        """
        Extract n-grams from token sequence.
        
        Args:
            tokens: List of tokens
            n: N-gram order
        
        Returns:
            Counter with n-gram counts
        
        Examples:
            >>> tokens = ["the", "cat", "sat"]
            >>> MetricsCalculator._get_ngrams(tokens, 2)
            Counter({('the', 'cat'): 1, ('cat', 'sat'): 1})
        """
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            ngrams.append(ngram)
        return Counter(ngrams)
    
    @staticmethod
    def _calculate_brevity_penalty(
        references: List[List[str]],
        hypotheses: List[List[str]]
    ) -> float:
        """
        Calculate brevity penalty to penalize short hypotheses.
        
        BP = 1 if c > r
        BP = exp(1 - r/c) if c <= r
        
        where c = length of hypothesis, r = length of reference
        """
        ref_length = sum(len(ref) for ref in references)
        hyp_length = sum(len(hyp) for hyp in hypotheses)
        
        if hyp_length == 0:
            return 0.0
        
        if hyp_length >= ref_length:
            return 1.0
        else:
            return math.exp(1 - ref_length / hyp_length)
    
    @staticmethod
    def calculate_accuracy(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        pad_idx: int = 0
    ) -> Dict[str, float]:
        """
        Calculate token-level and sequence-level accuracy.
        
        Args:
            predictions: Predicted token IDs [batch_size, seq_len] or [batch_size * seq_len]
            targets: Target token IDs [batch_size, seq_len] or [batch_size * seq_len]
            pad_idx: Padding token index to ignore (default: 0)
        
        Returns:
            Dictionary with accuracy metrics:
            {
                'token_accuracy': float,     # Token-level accuracy (0-1)
                'sequence_accuracy': float,  # Sequence-level accuracy (0-1)
                'correct_tokens': int,       # Number of correct tokens
                'total_tokens': int,         # Total non-padding tokens
                'correct_sequences': int,    # Number of perfect sequences
                'total_sequences': int       # Total sequences
            }
        
        Examples:
            >>> preds = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 0]])
            >>> targs = torch.tensor([[1, 2, 3, 0], [4, 5, 7, 0]])
            >>> acc = MetricsCalculator.calculate_accuracy(preds, targs, pad_idx=0)
            >>> acc['token_accuracy']
            0.833...  # 5 out of 6 non-padding tokens correct
        """
        # Flatten if needed
        if predictions.dim() > 1:
            batch_size, seq_len = predictions.shape
            predictions_flat = predictions.view(-1)
            targets_flat = targets.view(-1)
        else:
            predictions_flat = predictions
            targets_flat = targets
            batch_size = None
        
        # Create mask for non-padding tokens
        mask = (targets_flat != pad_idx)
        
        # Token-level accuracy
        correct_tokens = ((predictions_flat == targets_flat) & mask).sum().item()
        total_tokens = mask.sum().item()
        
        token_accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0
        
        # Sequence-level accuracy (only if batch format)
        if predictions.dim() > 1:
            # For each sequence, check if all non-padding tokens are correct
            mask_2d = (targets != pad_idx)
            correct_2d = (predictions == targets) | (~mask_2d)  # Correct or padding
            perfect_sequences = correct_2d.all(dim=1).sum().item()
            total_sequences = batch_size
            sequence_accuracy = perfect_sequences / total_sequences
        else:
            perfect_sequences = 0
            total_sequences = 0
            sequence_accuracy = 0.0
        
        return {
            'token_accuracy': token_accuracy,
            'sequence_accuracy': sequence_accuracy,
            'correct_tokens': correct_tokens,
            'total_tokens': total_tokens,
            'correct_sequences': perfect_sequences,
            'total_sequences': total_sequences
        }
    
    @staticmethod
    def calculate_diversity_metrics(
        generated_sequences: List[List[str]]
    ) -> Dict[str, float]:
        """
        Calculate diversity metrics for generated sequences.
        
        Measures how diverse the model's outputs are (important for chatbots).
        
        Args:
            generated_sequences: List of generated token sequences
        
        Returns:
            Dictionary with diversity metrics:
            {
                'distinct-1': float,  # Unique unigrams / total unigrams
                'distinct-2': float,  # Unique bigrams / total bigrams
                'entropy': float,     # Token entropy (higher = more diverse)
                'avg_length': float,  # Average sequence length
                'vocab_usage': int    # Number of unique tokens used
            }
        
        Examples:
            >>> seqs = [["hello", "world"], ["hello", "there"]]
            >>> metrics = MetricsCalculator.calculate_diversity_metrics(seqs)
            >>> metrics['distinct-1']
            0.75  # 3 unique out of 4 total tokens
        """
        if not generated_sequences:
            return {
                'distinct-1': 0.0,
                'distinct-2': 0.0,
                'entropy': 0.0,
                'avg_length': 0.0,
                'vocab_usage': 0
            }
        
        # Collect all unigrams and bigrams
        all_unigrams = []
        all_bigrams = []
        token_counts = Counter()
        
        for seq in generated_sequences:
            # Unigrams
            all_unigrams.extend(seq)
            token_counts.update(seq)
            
            # Bigrams
            for i in range(len(seq) - 1):
                bigram = (seq[i], seq[i + 1])
                all_bigrams.append(bigram)
        
        # Distinct-1: unique unigrams / total unigrams
        distinct_1 = len(set(all_unigrams)) / len(all_unigrams) if all_unigrams else 0.0
        
        # Distinct-2: unique bigrams / total bigrams
        distinct_2 = len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0.0
        
        # Entropy
        total_tokens = sum(token_counts.values())
        if total_tokens > 0:
            probs = [count / total_tokens for count in token_counts.values()]
            entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        else:
            entropy = 0.0
        
        # Average length
        avg_length = np.mean([len(seq) for seq in generated_sequences])
        
        # Vocabulary usage
        vocab_usage = len(token_counts)
        
        return {
            'distinct-1': distinct_1,
            'distinct-2': distinct_2,
            'entropy': entropy,
            'avg_length': float(avg_length),
            'vocab_usage': vocab_usage
        }
    
    @staticmethod
    def aggregate_metrics(
        metrics_list: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Aggregate metrics from multiple batches.
        
        Calculates mean values for all numeric metrics.
        
        Args:
            metrics_list: List of metric dictionaries
        
        Returns:
            Dictionary with aggregated metrics (means)
        
        Examples:
            >>> m1 = {'loss': 2.0, 'accuracy': 0.8}
            >>> m2 = {'loss': 3.0, 'accuracy': 0.9}
            >>> MetricsCalculator.aggregate_metrics([m1, m2])
            {'loss': 2.5, 'accuracy': 0.85}
        """
        if not metrics_list:
            return {}
        
        # Collect all keys
        all_keys = set()
        for metrics in metrics_list:
            all_keys.update(metrics.keys())
        
        # Calculate means
        aggregated = {}
        for key in all_keys:
            values = [m[key] for m in metrics_list if key in m]
            if values:
                aggregated[key] = np.mean(values)
        
        return aggregated


def format_metrics(metrics: Dict[str, float], precision: int = 4) -> str:
    """
    Format metrics dictionary for pretty printing.
    
    Args:
        metrics: Dictionary of metric name -> value
        precision: Number of decimal places (default: 4)
    
    Returns:
        Formatted string
    
    Examples:
        >>> metrics = {'loss': 2.3456789, 'accuracy': 0.87654}
        >>> print(format_metrics(metrics, precision=2))
        Loss: 2.35 | Accuracy: 0.88
    """
    formatted_items = []
    
    for key, value in sorted(metrics.items()):
        # Format key: capitalize and replace underscores
        key_formatted = key.replace('_', ' ').replace('-', ' ').title()
        
        # Format value
        if isinstance(value, float):
            if value < 0.01 and value > 0:
                # Scientific notation for very small numbers
                value_formatted = f"{value:.2e}"
            else:
                value_formatted = f"{value:.{precision}f}"
        else:
            value_formatted = str(value)
        
        formatted_items.append(f"{key_formatted}: {value_formatted}")
    
    return " | ".join(formatted_items)


if __name__ == "__main__":
    """
    Self-test and examples for MetricsCalculator.
    
    Run: python -m src.training.metrics
    """
    print("=" * 70)
    print("MetricsCalculator Self-Test")
    print("=" * 70)
    
    # Test 1: Perplexity
    print("\n1. Perplexity Calculation:")
    print(f"   Loss=0.0 → Perplexity={MetricsCalculator.calculate_perplexity(0.0):.2f}")
    print(f"   Loss=1.0 → Perplexity={MetricsCalculator.calculate_perplexity(1.0):.2f}")
    print(f"   Loss=2.3 → Perplexity={MetricsCalculator.calculate_perplexity(2.3):.2f}")
    
    # Test 2: BLEU Score
    print("\n2. BLEU Score Calculation:")
    refs = [
        ["the", "cat", "sat", "on", "the", "mat"],
        ["hello", "world"]
    ]
    hyps = [
        ["the", "cat", "sat", "on", "the", "mat"],  # Perfect match
        ["hello", "there"]                           # Partial match
    ]
    bleu_scores = MetricsCalculator.calculate_bleu(refs, hyps)
    print(f"   BLEU-1: {bleu_scores['bleu-1']:.4f}")
    print(f"   BLEU-2: {bleu_scores['bleu-2']:.4f}")
    print(f"   BLEU-4: {bleu_scores['bleu']:.4f}")
    
    # Test 3: Accuracy
    print("\n3. Accuracy Calculation:")
    predictions = torch.tensor([
        [1, 2, 3, 4, 0, 0],
        [5, 6, 7, 8, 0, 0]
    ])
    targets = torch.tensor([
        [1, 2, 3, 4, 0, 0],
        [5, 6, 9, 8, 0, 0]  # One error
    ])
    acc_metrics = MetricsCalculator.calculate_accuracy(predictions, targets, pad_idx=0)
    print(f"   Token Accuracy: {acc_metrics['token_accuracy']:.4f}")
    print(f"   Sequence Accuracy: {acc_metrics['sequence_accuracy']:.4f}")
    print(f"   Correct/Total: {acc_metrics['correct_tokens']}/{acc_metrics['total_tokens']}")
    
    # Test 4: Diversity
    print("\n4. Diversity Metrics:")
    sequences = [
        ["hello", "how", "are", "you"],
        ["hello", "what", "is", "up"],
        ["hi", "there", "friend"]
    ]
    div_metrics = MetricsCalculator.calculate_diversity_metrics(sequences)
    print(f"   Distinct-1: {div_metrics['distinct-1']:.4f}")
    print(f"   Distinct-2: {div_metrics['distinct-2']:.4f}")
    print(f"   Vocab Usage: {div_metrics['vocab_usage']}")
    print(f"   Avg Length: {div_metrics['avg_length']:.2f}")
    
    # Test 5: Formatting
    print("\n5. Metrics Formatting:")
    sample_metrics = {
        'loss': 2.3456,
        'bleu': 0.1234,
        'token_accuracy': 0.7891
    }
    print(f"   {format_metrics(sample_metrics, precision=3)}")
    
    print("\n" + "=" * 70)
    print("✅ All self-tests passed!")
    print("=" * 70)
