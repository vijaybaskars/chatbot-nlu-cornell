"""
Unit tests for Decoder module
"""
import torch
import pytest
from pathlib import Path

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.attention import create_attention_from_config
from src.models.decoder import Decoder, create_decoder_from_config


class TestDecoder:
    """Test Decoder module"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    @pytest.fixture
    def vocab(self, config):
        vocab_path = Path(config.data.processed_path) / 'vocab.pkl'
        return Vocabulary.load(str(vocab_path))
    
    @pytest.fixture
    def attention(self, config):
        return create_attention_from_config(config, 'bahdanau')
    
    @pytest.fixture
    def decoder(self, config, vocab, attention):
        return create_decoder_from_config(config, vocab, attention)
    
    def test_decoder_creation(self, decoder, config, vocab):
        """Test decoder is created with correct parameters"""
        assert decoder.vocab_size == len(vocab)
        assert decoder.embedding_dim == config.model.embedding_dim
        assert decoder.hidden_dim == config.model.hidden_dim
        assert decoder.num_layers == config.model.num_layers
        assert decoder.dropout == config.model.dropout
        assert decoder.pad_idx == vocab.pad_idx
    
    def test_decoder_forward_shape(self, decoder, config):
        """Test decoder forward pass produces correct shapes"""
        batch_size = 8
        src_len = 15
        hidden_dim = config.model.hidden_dim
        num_layers = config.model.num_layers
        vocab_size = decoder.vocab_size
        
        # Create dummy inputs
        input_token = torch.randint(0, vocab_size, (batch_size,))
        hidden = torch.randn(num_layers, batch_size, hidden_dim)
        cell = torch.randn(num_layers, batch_size, hidden_dim)
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        
        # Forward pass
        decoder.eval()
        with torch.no_grad():
            output, new_hidden, new_cell, attn_weights = decoder(
                input_token, hidden, cell, encoder_outputs
            )
        
        # Check shapes
        assert output.shape == (batch_size, vocab_size)
        assert new_hidden.shape == (num_layers, batch_size, hidden_dim)
        assert new_cell.shape == (num_layers, batch_size, hidden_dim)
        assert attn_weights.shape == (batch_size, src_len)
    
    def test_decoder_with_mask(self, decoder, config, vocab):
        """Test decoder handles padding mask correctly"""
        batch_size = 4
        src_len = 10
        hidden_dim = config.model.hidden_dim
        num_layers = config.model.num_layers
        
        input_token = torch.randint(1, decoder.vocab_size, (batch_size,))
        hidden = torch.randn(num_layers, batch_size, hidden_dim)
        cell = torch.randn(num_layers, batch_size, hidden_dim)
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        
        # Create mask
        mask = torch.zeros(batch_size, src_len, dtype=torch.bool)
        mask[:, -3:] = True  # Last 3 positions are padding
        
        decoder.eval()
        with torch.no_grad():
            output, _, _, attn_weights = decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )
        
        # Attention on masked positions should be near zero
        masked_attn = attn_weights[:, -3:]
        assert (masked_attn < 0.01).all()
        
        # Output should still be valid
        assert output.shape == (batch_size, decoder.vocab_size)
        assert not torch.isnan(output).any()
    
    def test_decoder_multi_step(self, decoder, config):
        """Test decoder can run multiple steps"""
        batch_size = 4
        src_len = 10
        num_steps = 5
        hidden_dim = config.model.hidden_dim
        num_layers = config.model.num_layers
        
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        hidden = torch.randn(num_layers, batch_size, hidden_dim)
        cell = torch.randn(num_layers, batch_size, hidden_dim)
        
        decoder.eval()
        with torch.no_grad():
            for step in range(num_steps):
                # Use random tokens (in real usage, would use predictions or ground truth)
                input_token = torch.randint(1, decoder.vocab_size, (batch_size,))
                
                output, hidden, cell, _ = decoder(
                    input_token, hidden, cell, encoder_outputs
                )
                
                # Should maintain correct shapes
                assert output.shape == (batch_size, decoder.vocab_size)
                assert hidden.shape == (num_layers, batch_size, hidden_dim)
                assert cell.shape == (num_layers, batch_size, hidden_dim)
    
    def test_decoder_gradient_flow(self, decoder, config):
        """Test gradients flow through decoder"""
        batch_size = 4
        src_len = 10
        hidden_dim = config.model.hidden_dim
        num_layers = config.model.num_layers
        
        input_token = torch.randint(0, decoder.vocab_size, (batch_size,))
        hidden = torch.randn(num_layers, batch_size, hidden_dim)
        cell = torch.randn(num_layers, batch_size, hidden_dim)
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        
        # Forward pass in training mode
        decoder.train()
        output, new_hidden, new_cell, attn_weights = decoder(
            input_token, hidden, cell, encoder_outputs
        )
        
        # Compute dummy loss and backward
        loss = output.sum() + new_hidden.sum() + new_cell.sum()
        loss.backward()
        
        # Check gradients exist
        for name, param in decoder.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
    
    def test_decoder_embedding_padding(self, decoder, vocab):
        """Test padding embeddings are zero"""
        decoder.eval()
        
        # Get embedding for padding token
        with torch.no_grad():
            pad_embedding = decoder.embedding(torch.tensor([vocab.pad_idx]))
        
        # Should be all zeros
        assert torch.allclose(pad_embedding, torch.zeros_like(pad_embedding)), \
            f"Padding embedding should be zero"
    
    def test_decoder_output_range(self, decoder, config):
        """Test decoder outputs are valid logits"""
        batch_size = 4
        src_len = 10
        hidden_dim = config.model.hidden_dim
        num_layers = config.model.num_layers
        
        input_token = torch.randint(0, decoder.vocab_size, (batch_size,))
        hidden = torch.randn(num_layers, batch_size, hidden_dim)
        cell = torch.randn(num_layers, batch_size, hidden_dim)
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        
        decoder.eval()
        with torch.no_grad():
            output, _, _, _ = decoder(input_token, hidden, cell, encoder_outputs)
        
        # Logits can be any real number
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        
        # After softmax, should be valid probabilities
        probs = torch.softmax(output, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
        assert (probs >= 0).all() and (probs <= 1).all()
    
    def test_decoder_deterministic(self, decoder, config):
        """Test decoder produces same output for same input"""
        batch_size = 4
        src_len = 10
        hidden_dim = config.model.hidden_dim
        num_layers = config.model.num_layers
        
        input_token = torch.randint(0, decoder.vocab_size, (batch_size,))
        hidden = torch.randn(num_layers, batch_size, hidden_dim)
        cell = torch.randn(num_layers, batch_size, hidden_dim)
        encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)
        
        decoder.eval()
        with torch.no_grad():
            out1, h1, c1, a1 = decoder(input_token, hidden, cell, encoder_outputs)
            out2, h2, c2, a2 = decoder(input_token, hidden, cell, encoder_outputs)
        
        assert torch.allclose(out1, out2)
        assert torch.allclose(h1, h2)
        assert torch.allclose(c1, c2)
        assert torch.allclose(a1, a2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
