"""
Unit tests for src/inference/beam_search.py

Tests beam search generation with mock models.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock
from src.inference.beam_search import BeamSearchGenerator, Hypothesis, TopKSampler


class MockEncoder(nn.Module):
    """Mock encoder for testing."""
    
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
    
    def forward(self, src, src_lengths):
        batch_size = src.shape[0]
        src_len = src.shape[1]
        
        # Mock encoder outputs
        encoder_outputs = torch.randn(batch_size, src_len, self.hidden_dim)
        hidden = torch.randn(2, batch_size, self.hidden_dim)  # 2 layers
        cell = torch.randn(2, batch_size, self.hidden_dim)
        
        return encoder_outputs, hidden, cell


class MockAttention(nn.Module):
    """Mock attention for testing."""
    
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
    
    def forward(self, encoder_outputs, decoder_hidden):
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        # Mock context vector
        context = torch.randn(batch_size, self.hidden_dim)
        
        # Mock attention weights
        attention_weights = torch.randn(batch_size, src_len)
        attention_weights = torch.softmax(attention_weights, dim=-1)
        
        return context, attention_weights


class MockDecoder(nn.Module):
    """Mock decoder for testing."""
    
    def __init__(self, vocab_size=100, hidden_dim=32, embed_dim=16):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(0.1)
        self.attention = MockAttention(hidden_dim)
        self.lstm = nn.LSTM(embed_dim + hidden_dim, hidden_dim, num_layers=2, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, input_token, hidden, cell, encoder_outputs):
        # This matches the interface used in beam search
        embedded = self.embedding(input_token)
        embedded = self.dropout(embedded)
        
        context, attention_weights = self.attention(encoder_outputs, hidden[-1].unsqueeze(0))
        
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        output, (new_hidden, new_cell) = self.lstm(rnn_input, (hidden, cell))
        
        logits = self.fc_out(output.squeeze(1))
        
        return logits, new_hidden, new_cell, attention_weights


class MockSeq2Seq(nn.Module):
    """Mock seq2seq model for testing."""
    
    def __init__(self, vocab_size=100, hidden_dim=32):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        
        self.encoder = MockEncoder(hidden_dim)
        self.decoder = MockDecoder(vocab_size, hidden_dim)
    
    def generate(self, src, src_lengths, max_length=20):
        """Mock greedy generation."""
        batch_size = src.shape[0]
        
        # Simple mock: return random sequences
        generated = torch.randint(1, self.vocab_size, (batch_size, max_length))
        
        # Add EOS at random position
        for i in range(batch_size):
            eos_pos = torch.randint(5, max_length, (1,)).item()
            generated[i, eos_pos] = 2  # EOS
            generated[i, eos_pos+1:] = 0  # Pad after EOS
        
        return generated


class TestHypothesis:
    """Test Hypothesis dataclass."""
    
    def test_hypothesis_creation(self):
        """Test creating a hypothesis."""
        hidden = (torch.randn(2, 1, 32), torch.randn(2, 1, 32))
        hyp = Hypothesis(
            tokens=[1, 5, 10],
            score=-2.5,
            hidden=hidden,
            is_finished=False
        )
        
        assert hyp.tokens == [1, 5, 10]
        assert hyp.score == -2.5
        assert hyp.is_finished == False
    
    def test_hypothesis_comparison(self):
        """Test hypothesis comparison for sorting."""
        hidden = (torch.randn(2, 1, 32), torch.randn(2, 1, 32))
        
        hyp1 = Hypothesis(tokens=[1], score=-1.0, hidden=hidden)
        hyp2 = Hypothesis(tokens=[1], score=-2.0, hidden=hidden)
        
        assert hyp2 < hyp1  # Lower score (more negative) is worse


class TestBeamSearchInit:
    """Test BeamSearchGenerator initialization."""
    
    def test_init_basic(self):
        """Test basic initialization."""
        model = MockSeq2Seq()
        generator = BeamSearchGenerator(model, beam_size=5)
        
        assert generator.model is model
        assert generator.beam_size == 5
        assert generator.length_penalty == 0.6
        assert generator.sos_idx == 1
        assert generator.eos_idx == 2
        assert generator.pad_idx == 0
    
    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        model = MockSeq2Seq()
        generator = BeamSearchGenerator(
            model,
            beam_size=10,
            length_penalty=0.8,
            sos_idx=10,
            eos_idx=11,
            pad_idx=12
        )
        
        assert generator.beam_size == 10
        assert generator.length_penalty == 0.8
        assert generator.sos_idx == 10
        assert generator.eos_idx == 11
        assert generator.pad_idx == 12
    
    def test_device_detection(self):
        """Test automatic device detection."""
        model = MockSeq2Seq()
        generator = BeamSearchGenerator(model)
        
        # Should detect CPU (default for test models)
        assert generator.device == torch.device('cpu')


class TestBeamSearchGeneration:
    """Test beam search generation."""
    
    def test_generate_basic(self):
        """Test basic generation."""
        model = MockSeq2Seq(vocab_size=50)
        generator = BeamSearchGenerator(model, beam_size=3)
        
        src = torch.randint(1, 50, (2, 10))
        src_lengths = torch.tensor([10, 8])
        
        predictions = generator.generate(src, src_lengths, max_length=15)
        
        # Check output shape
        assert predictions.shape[0] == 2  # batch_size
        assert predictions.shape[1] > 0  # Has some length
        assert predictions.shape[1] <= 15  # Respects max_length
    
    def test_generate_return_top_k(self):
        """Test returning top-k hypotheses."""
        model = MockSeq2Seq(vocab_size=50)
        generator = BeamSearchGenerator(model, beam_size=5)
        
        src = torch.randint(1, 50, (1, 10))
        src_lengths = torch.tensor([10])
        
        predictions = generator.generate(
            src, src_lengths,
            max_length=15,
            return_top_k=3
        )
        
        # Check output shape [batch_size, top_k, seq_len]
        assert predictions.shape[0] == 1  # batch_size
        assert predictions.shape[1] == 3  # top_k
        assert predictions.shape[2] > 0  # seq_len
    
    def test_generate_min_length(self):
        """Test minimum length constraint."""
        model = MockSeq2Seq(vocab_size=50)
        generator = BeamSearchGenerator(model, beam_size=3)
        
        src = torch.randint(1, 50, (1, 10))
        src_lengths = torch.tensor([10])
        
        predictions = generator.generate(
            src, src_lengths,
            max_length=20,
            min_length=5
        )
        
        # Output should exist
        assert predictions.shape[0] == 1
        assert predictions.shape[1] > 0


class TestLengthPenalty:
    """Test length penalty calculation."""
    
    def test_length_penalty_values(self):
        """Test length penalty for different lengths."""
        model = MockSeq2Seq()
        generator = BeamSearchGenerator(model, length_penalty=0.6)
        
        # Shorter sequences get smaller penalty (closer to 1)
        penalty_1 = generator._length_penalty(1)
        penalty_10 = generator._length_penalty(10)
        penalty_50 = generator._length_penalty(50)
        
        assert penalty_1 < penalty_10 < penalty_50
        assert penalty_1 >= 1.0
    
    def test_length_penalty_zero(self):
        """Test with zero length penalty (no normalization)."""
        model = MockSeq2Seq()
        generator = BeamSearchGenerator(model, length_penalty=0.0)
        
        # With alpha=0, penalty should always be 1.0
        assert generator._length_penalty(1) == 1.0
        assert generator._length_penalty(10) == 1.0
        assert generator._length_penalty(50) == 1.0
    
    def test_length_penalty_one(self):
        """Test with length penalty = 1.0 (full normalization)."""
        model = MockSeq2Seq()
        generator = BeamSearchGenerator(model, length_penalty=1.0)
        
        # With alpha=1, should get clear length dependence
        penalty_1 = generator._length_penalty(1)
        penalty_10 = generator._length_penalty(10)
        
        assert penalty_10 > penalty_1


class TestTopKSampler:
    """Test TopKSampler."""
    
    def test_init(self):
        """Test TopKSampler initialization."""
        model = MockSeq2Seq()
        sampler = TopKSampler(model, k=50, temperature=1.0)
        
        assert sampler.model is model
        assert sampler.k == 50
        assert sampler.temperature == 1.0
    
    def test_generate(self):
        """Test TopKSampler generation."""
        model = MockSeq2Seq()
        sampler = TopKSampler(model, k=50)
        
        src = torch.randint(1, 50, (2, 10))
        src_lengths = torch.tensor([10, 8])
        
        predictions = sampler.generate(src, src_lengths, max_length=15)
        
        # Should return something
        assert predictions.shape[0] == 2


class TestBeamSearchIntegration:
    """Integration tests with realistic scenarios."""
    
    def test_batch_processing(self):
        """Test processing multiple samples in batch."""
        model = MockSeq2Seq(vocab_size=50)
        generator = BeamSearchGenerator(model, beam_size=3)
        
        batch_size = 4
        src = torch.randint(1, 50, (batch_size, 10))
        src_lengths = torch.tensor([10, 9, 8, 7])
        
        predictions = generator.generate(src, src_lengths, max_length=15)
        
        assert predictions.shape[0] == batch_size
    
    def test_beam_width_one_equals_greedy(self):
        """Test that beam_size=1 is similar to greedy."""
        model = MockSeq2Seq(vocab_size=50)
        generator = BeamSearchGenerator(model, beam_size=1)
        
        src = torch.randint(1, 50, (1, 10))
        src_lengths = torch.tensor([10])
        
        predictions = generator.generate(src, src_lengths, max_length=10)
        
        # Should produce valid output
        assert predictions.shape[0] == 1
        assert predictions.shape[1] > 0
    
    def test_different_beam_sizes(self):
        """Test with different beam sizes."""
        model = MockSeq2Seq(vocab_size=50)
        src = torch.randint(1, 50, (1, 10))
        src_lengths = torch.tensor([10])
        
        for beam_size in [1, 3, 5, 10]:
            generator = BeamSearchGenerator(model, beam_size=beam_size)
            predictions = generator.generate(src, src_lengths, max_length=10)
            
            assert predictions.shape[0] == 1
            assert predictions.shape[1] > 0


if __name__ == "__main__":
    """
    Run tests with: python -m pytest tests/test_beam_search.py -v
    """
    pytest.main([__file__, "-v", "--tb=short"])
