"""
Unit tests for Attention mechanism
"""
import torch
import pytest
from pathlib import Path

from src.config import load_config
from src.models.attention import BahdanauAttention, LuongAttention, create_attention_from_config


class TestBahdanauAttention:
    """Test Bahdanau attention mechanism"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    @pytest.fixture
    def attention(self, config):
        return BahdanauAttention(config.model.hidden_dim)
    
    def test_attention_creation(self, attention, config):
        """Test attention is created with correct parameters"""
        assert attention.hidden_dim == config.model.hidden_dim
        assert hasattr(attention, 'query_projection')
        assert hasattr(attention, 'key_projection')
        assert hasattr(attention, 'attention_vector')
    
    def test_attention_forward_shape(self, attention):
        """Test attention forward pass produces correct shapes"""
        batch_size = 8
        src_len = 15
        hidden_dim = attention.hidden_dim
        
        # Create dummy inputs
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        # Forward pass
        context, attention_weights = attention(encoder_outputs, decoder_hidden)
        
        # Check shapes
        assert context.shape == (batch_size, hidden_dim)
        assert attention_weights.shape == (batch_size, src_len)
    
    def test_attention_weights_sum_to_one(self, attention):
        """Test attention weights sum to 1.0"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        _, attention_weights = attention(encoder_outputs, decoder_hidden)
        
        # Sum across source length dimension
        weights_sum = attention_weights.sum(dim=1)
        
        # Should be very close to 1.0
        assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-5)
    
    def test_attention_weights_range(self, attention):
        """Test attention weights are in [0, 1]"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        _, attention_weights = attention(encoder_outputs, decoder_hidden)
        
        # All weights should be >= 0 and <= 1
        assert (attention_weights >= 0).all()
        assert (attention_weights <= 1).all()
    
    def test_attention_with_mask(self, attention):
        """Test attention properly masks padding positions"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        # Create mask: last 3 positions are padding
        mask = torch.zeros(batch_size, src_len, dtype=torch.bool)
        mask[:, -3:] = True
        
        _, attention_weights = attention(encoder_outputs, decoder_hidden, mask)
        
        # Attention on masked positions should be near zero
        masked_weights = attention_weights[:, -3:]
        assert (masked_weights < 0.01).all(), \
            f"Masked weights too high: {masked_weights.max().item()}"
        
        # Weights should still sum to 1
        assert torch.allclose(
            attention_weights.sum(dim=1),
            torch.ones(batch_size),
            atol=1e-5
        )
    
    def test_attention_different_lengths(self, attention):
        """Test attention with different sequence lengths"""
        batch_size = 4
        hidden_dim = attention.hidden_dim
        
        # Different lengths
        lengths = [20, 15, 10, 5]
        max_len = max(lengths)
        
        encoder_outputs = torch.randn(batch_size, max_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        # Create mask based on lengths
        mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for i, length in enumerate(lengths):
            mask[i, length:] = True
        
        context, attention_weights = attention(encoder_outputs, decoder_hidden, mask)
        
        # Should work without errors
        assert context.shape == (batch_size, hidden_dim)
        assert attention_weights.shape == (batch_size, max_len)
    
    def test_attention_gradient_flow(self, attention):
        """Test gradients flow through attention"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim, requires_grad=True)
        decoder_hidden = torch.randn(batch_size, hidden_dim, requires_grad=True)
        
        # Forward pass
        context, attention_weights = attention(encoder_outputs, decoder_hidden)
        
        # Compute dummy loss and backward
        loss = context.sum() + attention_weights.sum()
        loss.backward()
        
        # Check gradients exist
        assert encoder_outputs.grad is not None
        assert decoder_hidden.grad is not None
        for name, param in attention.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
    
    def test_attention_deterministic(self, attention):
        """Test attention produces same output for same input"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        attention.eval()
        with torch.no_grad():
            context1, weights1 = attention(encoder_outputs, decoder_hidden)
            context2, weights2 = attention(encoder_outputs, decoder_hidden)
        
        assert torch.allclose(context1, context2)
        assert torch.allclose(weights1, weights2)


class TestLuongAttention:
    """Test Luong attention mechanism"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    @pytest.fixture
    def attention(self, config):
        return LuongAttention(config.model.hidden_dim)
    
    def test_attention_creation(self, attention, config):
        """Test Luong attention is created correctly"""
        assert attention.hidden_dim == config.model.hidden_dim
        assert hasattr(attention, 'attention_weight')
    
    def test_attention_forward_shape(self, attention):
        """Test Luong attention forward pass produces correct shapes"""
        batch_size = 8
        src_len = 15
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        context, attention_weights = attention(encoder_outputs, decoder_hidden)
        
        assert context.shape == (batch_size, hidden_dim)
        assert attention_weights.shape == (batch_size, src_len)
    
    def test_attention_weights_properties(self, attention):
        """Test Luong attention weights have correct properties"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        _, attention_weights = attention(encoder_outputs, decoder_hidden)
        
        # Sum to 1
        weights_sum = attention_weights.sum(dim=1)
        assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-5)
        
        # In range [0, 1]
        assert (attention_weights >= 0).all()
        assert (attention_weights <= 1).all()
    
    def test_luong_with_mask(self, attention):
        """Test Luong attention properly masks padding"""
        batch_size = 4
        src_len = 10
        hidden_dim = attention.hidden_dim
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        decoder_hidden = torch.randn(batch_size, hidden_dim)
        
        # Mask last 3 positions
        mask = torch.zeros(batch_size, src_len, dtype=torch.bool)
        mask[:, -3:] = True
        
        _, attention_weights = attention(encoder_outputs, decoder_hidden, mask)
        
        # Masked positions should have near-zero attention
        masked_weights = attention_weights[:, -3:]
        assert (masked_weights < 0.01).all()


class TestAttentionFactory:
    """Test attention factory function"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    def test_create_bahdanau(self, config):
        """Test creating Bahdanau attention from config"""
        attention = create_attention_from_config(config, 'bahdanau')
        assert isinstance(attention, BahdanauAttention)
        assert attention.hidden_dim == config.model.hidden_dim
    
    def test_create_luong(self, config):
        """Test creating Luong attention from config"""
        attention = create_attention_from_config(config, 'luong')
        assert isinstance(attention, LuongAttention)
        assert attention.hidden_dim == config.model.hidden_dim
    
    def test_invalid_attention_type(self, config):
        """Test error on invalid attention type"""
        with pytest.raises(ValueError):
            create_attention_from_config(config, 'invalid')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
