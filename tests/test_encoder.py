"""
Unit tests for Encoder module
"""
import torch
import pytest
from pathlib import Path

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.encoder import Encoder, create_encoder_from_config


class TestEncoder:
    """Test Encoder module"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    @pytest.fixture
    def vocab(self, config):
        vocab_path = Path(config.data.processed_path) / 'vocab.pkl'
        return Vocabulary.load(str(vocab_path))
    
    @pytest.fixture
    def encoder(self, config, vocab):
        return create_encoder_from_config(config, vocab)
    
    def test_encoder_creation(self, encoder, config, vocab):
        """Test encoder is created with correct parameters"""
        assert encoder.vocab_size == len(vocab)
        assert encoder.embedding_dim == config.model.embedding_dim
        assert encoder.hidden_dim == config.model.hidden_dim
        assert encoder.num_layers == config.model.num_layers
        assert encoder.dropout == config.model.dropout
        assert encoder.pad_idx == vocab.pad_idx
    
    def test_encoder_forward_shape(self, encoder, config):
        """Test encoder forward pass produces correct shapes"""
        batch_size = 8
        src_len = 15
        
        # Create dummy input
        src = torch.randint(0, encoder.vocab_size, (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        
        # Forward pass
        encoder.eval()
        with torch.no_grad():
            encoder_outputs, hidden, cell = encoder(src, src_lengths)
        
        # Check shapes
        assert encoder_outputs.shape == (batch_size, src_len, config.model.hidden_dim)
        assert hidden.shape == (config.model.num_layers, batch_size, config.model.hidden_dim)
        assert cell.shape == (config.model.num_layers, batch_size, config.model.hidden_dim)
    
    def test_encoder_with_padding(self, encoder, vocab):
        """Test encoder handles padding correctly"""
        batch_size = 4
        src_len = 10
        
        # Create input with padding (pad_idx = 0)
        src = torch.zeros(batch_size, src_len, dtype=torch.long)
        src[:, :5] = torch.randint(1, encoder.vocab_size, (batch_size, 5))  # First 5 are real
        src_lengths = torch.tensor([5, 5, 5, 5])
        
        # Forward pass
        encoder.eval()
        with torch.no_grad():
            encoder_outputs, hidden, cell = encoder(src, src_lengths)
        
        # Outputs should exist and not contain NaN
        assert not torch.isnan(encoder_outputs).any()
        assert not torch.isnan(hidden).any()
        assert not torch.isnan(cell).any()
    
    def test_encoder_different_lengths(self, encoder):
        """Test encoder handles different sequence lengths"""
        batch_size = 4
        src_len = 20
        
        # Create sequences with different lengths
        src = torch.randint(1, encoder.vocab_size, (batch_size, src_len))
        src_lengths = torch.tensor([20, 15, 10, 5])
        
        # Zero out padding
        for i, length in enumerate(src_lengths):
            src[i, length:] = encoder.pad_idx
        
        # Forward pass
        encoder.eval()
        with torch.no_grad():
            encoder_outputs, hidden, cell = encoder(src, src_lengths)
        
        # Should work without errors
        assert encoder_outputs.shape[0] == batch_size
        assert hidden.shape[1] == batch_size
    
    def test_encoder_single_sequence(self, encoder):
        """Test encoder with batch size 1"""
        src = torch.randint(1, encoder.vocab_size, (1, 10))
        src_lengths = torch.tensor([10])
        
        encoder.eval()
        with torch.no_grad():
            encoder_outputs, hidden, cell = encoder(src, src_lengths)
        
        assert encoder_outputs.shape[0] == 1
        assert hidden.shape[1] == 1
        assert cell.shape[1] == 1
    
    def test_encoder_gradient_flow(self, encoder):
        """Test gradients flow through encoder"""
        batch_size = 4
        src_len = 10
        
        src = torch.randint(0, encoder.vocab_size, (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        
        # Forward pass in training mode
        encoder.train()
        encoder_outputs, hidden, cell = encoder(src, src_lengths)
        
        # Compute dummy loss and backward
        loss = encoder_outputs.sum() + hidden.sum() + cell.sum()
        loss.backward()
        
        # Check gradients exist
        for name, param in encoder.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
    
    def test_encoder_embedding_padding(self, encoder, vocab):
        """Test padding embeddings are zero"""
        # Ensure encoder is in eval mode
        encoder.eval()
        
        # Get embedding for padding token
        with torch.no_grad():
            pad_embedding = encoder.embedding(torch.tensor([vocab.pad_idx]))
        
        # Should be all zeros
        assert torch.allclose(pad_embedding, torch.zeros_like(pad_embedding)), \
            f"Padding embedding should be zero, got: {pad_embedding}"
    
    def test_encoder_deterministic(self, encoder):
        """Test encoder produces same output for same input"""
        src = torch.randint(1, encoder.vocab_size, (4, 10))
        src_lengths = torch.tensor([10, 8, 6, 4])
        
        encoder.eval()
        with torch.no_grad():
            out1, h1, c1 = encoder(src, src_lengths)
            out2, h2, c2 = encoder(src, src_lengths)
        
        assert torch.allclose(out1, out2)
        assert torch.allclose(h1, h2)
        assert torch.allclose(c1, c2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
