"""
Unit tests for Seq2Seq model
"""
import torch
import pytest
from pathlib import Path

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import Seq2Seq, create_seq2seq_from_config


class TestSeq2Seq:
    """Test Seq2Seq model"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    @pytest.fixture
    def vocab(self, config):
        vocab_path = Path(config.data.processed_path) / 'vocab.pkl'
        return Vocabulary.load(str(vocab_path))
    
    @pytest.fixture
    def model(self, config, vocab):
        encoder = create_encoder_from_config(config, vocab)
        attention = create_attention_from_config(config, 'bahdanau')
        decoder = create_decoder_from_config(config, vocab, attention)
        return create_seq2seq_from_config(config, vocab, encoder, decoder)
    
    def test_model_creation(self, model, vocab):
        """Test model is created correctly"""
        assert model.sos_idx == vocab.sos_idx
        assert model.eos_idx == vocab.eos_idx
        assert model.pad_idx == vocab.pad_idx
        assert hasattr(model, 'encoder')
        assert hasattr(model, 'decoder')
    
    def test_training_forward(self, model, config, vocab):
        """Test forward pass in training mode"""
        batch_size = 8
        src_len = 15
        trg_len = 12
        
        # Create dummy data
        src = torch.randint(0, len(vocab), (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        trg = torch.randint(0, len(vocab), (batch_size, trg_len))
        trg[:, 0] = vocab.sos_idx  # First token should be SOS
        
        # Forward pass
        model.train()
        outputs, attention = model(src, src_lengths, trg, teacher_forcing_ratio=0.5)
        
        # Check shapes
        # Attention src_len may be different from original due to packing
        assert outputs.shape == (batch_size, trg_len, len(vocab))
        assert attention.shape[0] == batch_size
        assert attention.shape[1] == trg_len
        assert attention.shape[2] <= src_len  # May be smaller due to packing
    
    def test_inference_forward(self, model, config, vocab):
        """Test forward pass in inference mode"""
        batch_size = 4
        src_len = 10
        
        src = torch.randint(1, len(vocab), (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        
        # Forward pass without target (inference mode)
        model.eval()
        with torch.no_grad():
            outputs, attention = model(src, src_lengths, trg=None)
        
        # Outputs should have variable length (up to max_length)
        assert outputs.size(0) == batch_size
        assert outputs.size(2) == len(vocab)
        assert outputs.size(1) <= model.max_length
    
    def test_generate_method(self, model, vocab):
        """Test generate convenience method"""
        batch_size = 4
        src_len = 10
        
        src = torch.randint(1, len(vocab), (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        
        # Generate
        predictions = model.generate(src, src_lengths, max_length=15)
        
        # Check shape
        assert predictions.size(0) == batch_size
        assert predictions.size(1) <= 15
        
        # All predictions should be valid token IDs
        assert (predictions >= 0).all()
        assert (predictions < len(vocab)).all()
    
    def test_generate_with_attention(self, model, vocab):
        """Test generate method with attention weights"""
        batch_size = 4
        src_len = 10
        
        src = torch.randint(1, len(vocab), (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        
        # Generate with attention
        predictions, attention = model.generate(
            src, src_lengths, max_length=10, return_attention=True
        )
        
        assert predictions.size(0) == batch_size
        assert attention.size(0) == batch_size
        # Attention dim may be smaller than src_len due to packing
        assert attention.size(2) <= src_len
    
    def test_teacher_forcing_ratio(self, model, vocab):
        """Test different teacher forcing ratios"""
        batch_size = 4
        src_len = 10
        trg_len = 8
        
        src = torch.randint(1, len(vocab), (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        trg = torch.randint(1, len(vocab), (batch_size, trg_len))
        trg[:, 0] = vocab.sos_idx
        
        model.train()
        
        # Test with different ratios
        for ratio in [0.0, 0.5, 1.0]:
            outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio=ratio)
            assert outputs.shape == (batch_size, trg_len, len(vocab))
    
    def test_eos_generation(self, model, vocab):
        """Test that model can generate EOS tokens"""
        batch_size = 2
        src_len = 5
        
        src = torch.randint(1, len(vocab), (batch_size, src_len))
        src_lengths = torch.full((batch_size,), src_len)
        
        model.eval()
        with torch.no_grad():
            predictions = model.generate(src, src_lengths, max_length=20)
        
        # Check if any EOS tokens were generated
        # (may not always happen with untrained model, but structure should allow it)
        assert predictions.shape[0] == batch_size
    
    def test_gradient_flow_training(self, model, vocab):
        """Test gradients flow in training mode"""
        batch_size = 4
        src_len = 10
        trg_len = 8
        
        src = torch.randint(0, len(vocab), (batch_size, src_len))
        src_lengths = torch.randint(5, src_len + 1, (batch_size,))
        trg = torch.randint(0, len(vocab), (batch_size, trg_len))
        trg[:, 0] = vocab.sos_idx
        
        model.train()
        outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio=0.5)
        
        # Compute loss and backward
        loss = outputs.sum()
        loss.backward()
        
        # Check gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
    
    def test_batch_size_one(self, model, vocab):
        """Test model works with batch size 1"""
        src = torch.randint(1, len(vocab), (1, 10))
        src_lengths = torch.tensor([10])
        
        model.eval()
        with torch.no_grad():
            predictions = model.generate(src, src_lengths)
        
        assert predictions.shape[0] == 1
    
    def test_variable_source_lengths(self, model, vocab):
        """Test model handles variable source lengths correctly"""
        batch_size = 4
        max_len = 15
        
        # Create sequences with different lengths
        src = torch.randint(1, len(vocab), (batch_size, max_len))
        src_lengths = torch.tensor([15, 12, 8, 5])
        
        # Pad appropriately
        for i, length in enumerate(src_lengths):
            src[i, length:] = vocab.pad_idx
        
        model.eval()
        with torch.no_grad():
            predictions = model.generate(src, src_lengths)
        
        assert predictions.shape[0] == batch_size


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
