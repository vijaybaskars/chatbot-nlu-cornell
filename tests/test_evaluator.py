"""
Unit tests for src/training/evaluator.py

Tests the Evaluator class with mock models and data.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock
from src.training.evaluator import Evaluator


class MockModel(nn.Module):
    """Mock seq2seq model for testing."""
    
    def __init__(self, vocab_size=100, hidden_dim=32):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
    
    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):
        """Mock forward pass."""
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        
        # Random logits
        outputs = torch.randn(batch_size, trg_len, self.vocab_size)
        
        # Random attention weights
        src_len = src.shape[1]
        attention_weights = torch.randn(batch_size, trg_len, src_len)
        attention_weights = torch.softmax(attention_weights, dim=-1)
        
        return outputs, attention_weights
    
    def generate(self, src, src_lengths, max_length=20):
        """Mock generation."""
        batch_size = src.shape[0]
        
        # Generate random sequences
        generated = torch.randint(1, self.vocab_size, (batch_size, max_length))
        
        # Add EOS token at random positions
        for i in range(batch_size):
            eos_pos = torch.randint(5, max_length, (1,)).item()
            generated[i, eos_pos:] = 0  # Pad after EOS
        
        return generated


class MockVocab:
    """Mock vocabulary for testing."""
    
    def __init__(self, size=100):
        self.size = size
        self.pad_idx = 0
        self.sos_idx = 1
        self.eos_idx = 2
        self.unk_idx = 3
    
    def decode(self, ids, remove_special=True):
        """Mock decode."""
        tokens = [f"word_{i}" for i in ids]
        if remove_special:
            # Remove special tokens
            tokens = [t for i, t in enumerate(tokens) if ids[i] not in [0, 1, 2, 3]]
        return tokens
    
    def __len__(self):
        return self.size


class TestEvaluatorInit:
    """Test Evaluator initialization."""
    
    def test_init_basic(self):
        """Test basic initialization."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        
        evaluator = Evaluator(model, vocab, device)
        
        assert evaluator.model is model
        assert evaluator.vocab is vocab
        assert evaluator.device == device
        assert evaluator.pad_idx == 0
        assert evaluator.sos_idx == 1
        assert evaluator.eos_idx == 2
    
    def test_init_custom_indices(self):
        """Test initialization with custom token indices."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        
        evaluator = Evaluator(
            model, vocab, device,
            pad_idx=10, sos_idx=11, eos_idx=12
        )
        
        assert evaluator.pad_idx == 10
        assert evaluator.sos_idx == 11
        assert evaluator.eos_idx == 12
    
    def test_criterion_created(self):
        """Test that loss criterion is created."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        
        evaluator = Evaluator(model, vocab, device)
        
        assert isinstance(evaluator.criterion, nn.CrossEntropyLoss)


class TestEvaluate:
    """Test main evaluate method."""
    
    def create_mock_dataloader(self, num_batches=3, batch_size=4):
        """Create mock dataloader."""
        batches = []
        for _ in range(num_batches):
            src = torch.randint(1, 100, (batch_size, 10))
            src_lengths = torch.randint(5, 10, (batch_size,))
            trg = torch.randint(1, 100, (batch_size, 12))
            trg_lengths = torch.randint(5, 12, (batch_size,))
            batches.append((src, src_lengths, trg, trg_lengths))
        
        return batches
    
    def test_evaluate_basic(self):
        """Test basic evaluation."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=2, batch_size=4)
        
        results = evaluator.evaluate(
            dataloader,
            compute_bleu=False,
            compute_diversity=False,
            verbose=False
        )
        
        # Check required keys
        assert 'loss' in results
        assert 'perplexity' in results
        assert 'accuracy' in results
        assert 'num_samples' in results
        assert 'num_batches' in results
        assert 'time_elapsed' in results
        
        # Check values are reasonable
        assert results['loss'] > 0
        assert results['perplexity'] > 1
        assert results['num_samples'] == 8  # 2 batches * 4 samples
        assert results['num_batches'] == 2
        assert results['time_elapsed'] > 0
    
    def test_evaluate_with_bleu(self):
        """Test evaluation with BLEU scores."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=2)
        
        results = evaluator.evaluate(
            dataloader,
            compute_bleu=True,
            compute_diversity=False,
            verbose=False
        )
        
        assert 'bleu' in results
        assert 'bleu-1' in results['bleu']
        assert 'bleu-2' in results['bleu']
        assert 'bleu-3' in results['bleu']
        assert 'bleu-4' in results['bleu']
        assert 'bleu' in results['bleu']
    
    def test_evaluate_with_diversity(self):
        """Test evaluation with diversity metrics."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=2)
        
        results = evaluator.evaluate(
            dataloader,
            compute_bleu=False,
            compute_diversity=True,
            verbose=False
        )
        
        assert 'diversity' in results
        assert 'distinct-1' in results['diversity']
        assert 'distinct-2' in results['diversity']
        assert 'entropy' in results['diversity']
        assert 'vocab_usage' in results['diversity']
        assert 'avg_length' in results['diversity']
    
    def test_evaluate_max_batches(self):
        """Test evaluation with max_batches limit."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=5)
        
        results = evaluator.evaluate(
            dataloader,
            max_batches=2,
            compute_bleu=False,
            compute_diversity=False,
            verbose=False
        )
        
        assert results['num_batches'] == 2
    
    def test_evaluate_accuracy_metrics(self):
        """Test that accuracy metrics are correct structure."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=2)
        
        results = evaluator.evaluate(
            dataloader,
            compute_bleu=False,
            compute_diversity=False,
            verbose=False
        )
        
        acc = results['accuracy']
        assert 'token_accuracy' in acc
        assert 'sequence_accuracy' in acc
        assert 'correct_tokens' in acc
        assert 'total_tokens' in acc
        assert 'correct_sequences' in acc
        assert 'total_sequences' in acc
        
        # Values should be in valid ranges
        assert 0 <= acc['token_accuracy'] <= 1
        assert 0 <= acc['sequence_accuracy'] <= 1


class TestEvaluateSamples:
    """Test sample evaluation."""
    
    def create_mock_dataloader(self, num_batches=2, batch_size=4):
        """Create mock dataloader."""
        batches = []
        for _ in range(num_batches):
            src = torch.randint(1, 100, (batch_size, 10))
            src_lengths = torch.randint(5, 10, (batch_size,))
            trg = torch.randint(1, 100, (batch_size, 12))
            trg_lengths = torch.randint(5, 12, (batch_size,))
            batches.append((src, src_lengths, trg, trg_lengths))
        
        return batches
    
    def test_evaluate_samples_basic(self):
        """Test basic sample evaluation."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=2)
        
        samples = evaluator.evaluate_samples(
            dataloader,
            num_samples=3
        )
        
        assert len(samples) == 3
        
        # Check sample structure
        for sample in samples:
            assert 'source' in sample
            assert 'target' in sample
            assert 'prediction' in sample
            assert 'source_ids' in sample
            assert 'target_ids' in sample
            assert 'prediction_ids' in sample
            
            assert isinstance(sample['source'], list)
            assert isinstance(sample['target'], list)
            assert isinstance(sample['prediction'], list)
    
    def test_evaluate_samples_limit(self):
        """Test that num_samples is respected."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=5, batch_size=10)
        
        samples = evaluator.evaluate_samples(
            dataloader,
            num_samples=5
        )
        
        assert len(samples) == 5
    
    def test_evaluate_samples_custom_length(self):
        """Test custom max_length."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        dataloader = self.create_mock_dataloader(num_batches=1)
        
        samples = evaluator.evaluate_samples(
            dataloader,
            num_samples=2,
            max_length=30
        )
        
        assert len(samples) == 2
        # Predictions should exist (length can vary due to EOS)
        for sample in samples:
            assert len(sample['prediction_ids']) > 0


class TestPrintReport:
    """Test report printing."""
    
    def test_print_report_basic(self, capsys):
        """Test basic report printing."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        # Mock results
        results = {
            'loss': 2.5,
            'perplexity': 12.18,
            'accuracy': {
                'token_accuracy': 0.75,
                'sequence_accuracy': 0.25,
                'correct_tokens': 750,
                'total_tokens': 1000,
                'correct_sequences': 25,
                'total_sequences': 100
            },
            'num_samples': 100,
            'num_batches': 10,
            'time_elapsed': 5.5
        }
        
        evaluator.print_evaluation_report(results)
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Check key elements are in output
        assert 'EVALUATION REPORT' in output
        assert '2.5' in output or '2.50' in output  # Loss
        assert '12.18' in output  # Perplexity
        assert '75' in output  # Token accuracy
        assert '100' in output  # Samples
    
    def test_print_report_with_bleu(self, capsys):
        """Test report with BLEU scores."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        results = {
            'loss': 2.5,
            'perplexity': 12.18,
            'accuracy': {
                'token_accuracy': 0.75,
                'sequence_accuracy': 0.25,
                'correct_tokens': 750,
                'total_tokens': 1000,
                'correct_sequences': 25,
                'total_sequences': 100
            },
            'bleu': {
                'bleu-1': 0.40,
                'bleu-2': 0.25,
                'bleu-3': 0.15,
                'bleu': 0.10
            },
            'num_samples': 100,
            'num_batches': 10,
            'time_elapsed': 5.5
        }
        
        evaluator.print_evaluation_report(results)
        
        captured = capsys.readouterr()
        output = captured.out
        
        assert 'BLEU' in output
        assert '0.40' in output or '0.4' in output  # BLEU-1
    
    def test_print_report_with_diversity(self, capsys):
        """Test report with diversity metrics."""
        model = MockModel()
        vocab = MockVocab()
        device = torch.device('cpu')
        evaluator = Evaluator(model, vocab, device)
        
        results = {
            'loss': 2.5,
            'perplexity': 12.18,
            'accuracy': {
                'token_accuracy': 0.75,
                'sequence_accuracy': 0.25,
                'correct_tokens': 750,
                'total_tokens': 1000,
                'correct_sequences': 25,
                'total_sequences': 100
            },
            'diversity': {
                'distinct-1': 0.15,
                'distinct-2': 0.30,
                'entropy': 5.5,
                'vocab_usage': 500,
                'avg_length': 15.5
            },
            'num_samples': 100,
            'num_batches': 10,
            'time_elapsed': 5.5
        }
        
        evaluator.print_evaluation_report(results)
        
        captured = capsys.readouterr()
        output = captured.out
        
        assert 'Diversity' in output
        assert '500' in output  # Vocab usage


if __name__ == "__main__":
    """
    Run tests with: python -m pytest tests/test_evaluator.py -v
    """
    pytest.main([__file__, "-v", "--tb=short"])
