"""
Integration tests for Phase 2
Tests interaction between Phase 1 and Phase 2 components
"""
import torch
import pytest
from pathlib import Path

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.data.dataset import create_dataloaders
from src.utils.device import get_device


class TestPhase1Integration:
    """Test that Phase 1 components work correctly"""
    
    @pytest.fixture
    def config(self):
        return load_config('config.yaml')
    
    @pytest.fixture
    def vocab(self, config):
        vocab_path = Path(config.data.processed_path) / 'vocab.pkl'
        return Vocabulary.load(str(vocab_path))
    
    @pytest.fixture
    def dataloaders(self, config, vocab):
        return create_dataloaders(config, vocab)
    
    def test_config_loading(self, config):
        """Test config loads with correct values"""
        assert config.model.embedding_dim == 256
        assert config.model.hidden_dim == 512
        assert config.model.num_layers == 2
        assert config.training.batch_size == 64
    
    def test_vocabulary_loading(self, vocab):
        """Test vocabulary loads with correct special tokens"""
        assert len(vocab) == 10004
        assert vocab.pad_idx == 0
        assert vocab.sos_idx == 1
        assert vocab.eos_idx == 2
        assert vocab.unk_idx == 3
    
    def test_dataloader_creation(self, dataloaders):
        """Test dataloaders are created correctly"""
        train_loader, val_loader, test_loader = dataloaders
        assert len(train_loader) > 0
        assert len(val_loader) > 0
        assert len(test_loader) > 0
    
    def test_batch_shapes(self, dataloaders, config):
        """Test batch shapes are correct"""
        train_loader, _, _ = dataloaders
        inputs, input_lengths, outputs, output_lengths = next(iter(train_loader))
        
        batch_size = config.training.batch_size
        assert inputs.shape[0] == batch_size
        assert input_lengths.shape[0] == batch_size
        assert outputs.shape[0] == batch_size
        assert output_lengths.shape[0] == batch_size
    
    def test_special_tokens(self, dataloaders, vocab):
        """Test special tokens are used correctly"""
        train_loader, _, _ = dataloaders
        inputs, _, outputs, _ = next(iter(train_loader))
        
        # All outputs should start with SOS
        assert (outputs[:, 0] == vocab.sos_idx).all()
        
        # Padding should use PAD token
        assert vocab.pad_idx == 0
    
    def test_device_detection(self, config):
        """Test device detection works"""
        force_device = config.device.force if hasattr(config, 'device') else None
        device = get_device(force_device)
        assert str(device) in ['mps', 'cuda', 'cpu']


class TestPhase2Setup:
    """Test Phase 2 setup is ready"""
    
    def test_models_directory_exists(self):
        """Test src/models directory exists"""
        assert Path('src/models').exists()
        assert Path('src/models/__init__.py').exists()
    
    def test_training_directory_exists(self):
        """Test src/training directory exists"""
        assert Path('src/training').exists()
        assert Path('src/training/__init__.py').exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
