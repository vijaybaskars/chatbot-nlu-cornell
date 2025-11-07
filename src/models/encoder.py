"""
Encoder module for Seq2Seq model
Implements LSTM-based encoder with embedding layer
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """
    LSTM-based encoder that processes input sequences.
    
    Architecture:
        Input [batch_size, seq_len] 
        → Embedding [batch_size, seq_len, embedding_dim]
        → LSTM [batch_size, seq_len, hidden_dim]
        → Output: encoder_outputs, (hidden, cell)
    
    Args:
        vocab_size (int): Size of vocabulary (typically 10004 from Phase 1)
        embedding_dim (int): Dimension of embeddings (256)
        hidden_dim (int): Dimension of LSTM hidden state (512)
        num_layers (int): Number of LSTM layers (2)
        dropout (float): Dropout probability (0.1)
        pad_idx (int): Index of padding token (0)
        
    Inputs:
        src (torch.Tensor): Input sequences [batch_size, src_len]
        src_lengths (torch.Tensor): Actual lengths before padding [batch_size]
        
    Outputs:
        encoder_outputs (torch.Tensor): All hidden states [batch_size, src_len, hidden_dim]
        hidden (torch.Tensor): Final hidden state [num_layers, batch_size, hidden_dim]
        cell (torch.Tensor): Final cell state [num_layers, batch_size, hidden_dim]
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        pad_idx: int
    ):
        super().__init__()
        
        # Store configuration
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pad_idx = pad_idx
        
        # Embedding layer
        # padding_idx ensures padding tokens have zero embeddings
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        # LSTM layer
        # dropout is applied between LSTM layers (not after the last layer)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,  # Input shape: [batch, seq, feature]
            bidirectional=False
        )
        
        # Dropout layer (applied to embeddings)
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder.
        
        Args:
            src: Input token indices [batch_size, src_len]
            src_lengths: Actual sequence lengths [batch_size]
            
        Returns:
            encoder_outputs: All LSTM outputs [batch_size, src_len, hidden_dim]
            hidden: Final hidden state [num_layers, batch_size, hidden_dim]
            cell: Final cell state [num_layers, batch_size, hidden_dim]
        """
        # src: [batch_size, src_len]
        # src_lengths: [batch_size]
        
        # 1. Embed the input tokens
        # embedded: [batch_size, src_len, embedding_dim]
        embedded = self.embedding(src)
        
        # 2. Apply dropout to embeddings
        embedded = self.dropout_layer(embedded)
        
        # 3. Pack padded sequences for efficient LSTM processing
        # This tells LSTM to skip padding tokens
        # src_lengths must be on CPU for pack_padded_sequence
        src_lengths_cpu = src_lengths.cpu()
        
        # Sort sequences by length (required by pack_padded_sequence)
        # We'll need to unsort after LSTM
        sorted_lengths, sorted_idx = src_lengths_cpu.sort(descending=True)
        sorted_embedded = embedded[sorted_idx]
        
        # Pack the sequences
        packed_embedded = pack_padded_sequence(
            sorted_embedded,
            sorted_lengths,
            batch_first=True,
            enforce_sorted=True
        )
        
        # 4. Pass through LSTM
        # packed_outputs: PackedSequence
        # hidden: [num_layers, batch_size, hidden_dim]
        # cell: [num_layers, batch_size, hidden_dim]
        packed_outputs, (hidden, cell) = self.lstm(packed_embedded)
        
        # 5. Unpack the sequences
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True
        )
        
        # 6. Unsort to restore original order
        _, unsorted_idx = sorted_idx.sort()
        encoder_outputs = encoder_outputs[unsorted_idx]
        hidden = hidden[:, unsorted_idx, :]
        cell = cell[:, unsorted_idx, :]
        
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        # hidden: [num_layers, batch_size, hidden_dim]
        # cell: [num_layers, batch_size, hidden_dim]
        return encoder_outputs, hidden, cell
    
    def init_weights(self):
        """
        Initialize weights using Xavier uniform initialization.
        This helps with training stability.
        
        Note: Embedding padding_idx is automatically kept at zero by PyTorch.
        """
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # Ensure padding embedding is zero (PyTorch should handle this, but be explicit)
        with torch.no_grad():
            self.embedding.weight[self.pad_idx].fill_(0)


def create_encoder_from_config(config, vocab):
    """
    Factory function to create Encoder from config and vocabulary.
    
    This ensures proper integration with Phase 1 components.
    
    Args:
        config: Config object from load_config()
        vocab: Vocabulary object from Vocabulary.load()
        
    Returns:
        Encoder: Configured encoder module
        
    Example:
        >>> from src.config import load_config
        >>> from src.data.preprocessing import Vocabulary
        >>> 
        >>> config = load_config('config.yaml')
        >>> vocab = Vocabulary.load('data/processed/vocab.pkl')
        >>> encoder = create_encoder_from_config(config, vocab)
        >>> 
        >>> # Move to device
        >>> from src.utils.device import get_device
        >>> device = get_device(config.device.force if hasattr(config, 'device') else None)
        >>> encoder = encoder.to(device)
    """
    encoder = Encoder(
        vocab_size=len(vocab),  # 10004 from Phase 1
        embedding_dim=config.model.embedding_dim,  # 256
        hidden_dim=config.model.hidden_dim,  # 512
        num_layers=config.model.num_layers,  # 2
        dropout=config.model.dropout,  # 0.1
        pad_idx=vocab.pad_idx  # 0
    )
    
    # Initialize weights
    encoder.init_weights()
    
    return encoder


if __name__ == "__main__":
    """
    Test the encoder with actual Phase 1 data
    """
    print("=" * 60)
    print("ENCODER MODULE TEST")
    print("=" * 60)
    
    # Import Phase 1 components
    from pathlib import Path
    import sys
    
    # Add src to path if running as script
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    from src.config import load_config
    from src.data.preprocessing import Vocabulary
    from src.data.dataset import create_dataloaders
    from src.utils.device import get_device
    
    # Load configuration
    config = load_config('config.yaml')
    print(f"✅ Config loaded")
    
    # Load vocabulary
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    print(f"✅ Vocabulary loaded: {len(vocab)} words")
    
    # Create encoder
    encoder = create_encoder_from_config(config, vocab)
    print(f"✅ Encoder created:")
    print(f"   - Input: vocab_size={len(vocab)}")
    print(f"   - Embedding: {config.model.embedding_dim}D")
    print(f"   - Hidden: {config.model.hidden_dim}D")
    print(f"   - Layers: {config.model.num_layers}")
    print(f"   - Dropout: {config.model.dropout}")
    
    # Move to device
    force_device = config.device.force if hasattr(config, 'device') else None
    device = get_device(force_device)
    encoder = encoder.to(device)
    print(f"✅ Encoder moved to device: {device}")
    
    # Get a batch from DataLoader
    train_loader, _, _ = create_dataloaders(config, vocab)
    inputs, input_lengths, _, _ = next(iter(train_loader))
    print(f"\n✅ Got batch from DataLoader:")
    print(f"   - inputs shape: {inputs.shape}")
    print(f"   - input_lengths shape: {input_lengths.shape}")
    
    # Move batch to device
    inputs = inputs.to(device)
    input_lengths = input_lengths.to(device)
    
    # Forward pass
    encoder.eval()  # Set to eval mode
    with torch.no_grad():
        encoder_outputs, hidden, cell = encoder(inputs, input_lengths)
    
    print(f"\n✅ Forward pass successful:")
    print(f"   - encoder_outputs shape: {encoder_outputs.shape}")
    print(f"   - hidden shape: {hidden.shape}")
    print(f"   - cell shape: {cell.shape}")
    
    # Verify shapes
    batch_size = config.training.batch_size
    src_len = inputs.shape[1]
    hidden_dim = config.model.hidden_dim
    num_layers = config.model.num_layers
    
    assert encoder_outputs.shape == (batch_size, src_len, hidden_dim), \
        f"encoder_outputs shape mismatch: {encoder_outputs.shape}"
    assert hidden.shape == (num_layers, batch_size, hidden_dim), \
        f"hidden shape mismatch: {hidden.shape}"
    assert cell.shape == (num_layers, batch_size, hidden_dim), \
        f"cell shape mismatch: {cell.shape}"
    
    print("\n✅ All shape assertions passed!")
    
    # Check for NaN or Inf
    assert not torch.isnan(encoder_outputs).any(), "encoder_outputs contains NaN"
    assert not torch.isinf(encoder_outputs).any(), "encoder_outputs contains Inf"
    assert not torch.isnan(hidden).any(), "hidden contains NaN"
    assert not torch.isinf(hidden).any(), "hidden contains Inf"
    
    print("✅ No NaN or Inf values detected!")
    
    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Statistics:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    print("\n" + "=" * 60)
    print("🎉 ENCODER TEST PASSED - READY FOR ATTENTION!")
    print("=" * 60)
