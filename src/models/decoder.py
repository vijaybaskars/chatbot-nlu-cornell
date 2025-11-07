"""
Decoder module for Seq2Seq model
Implements LSTM-based decoder with attention mechanism
"""
import torch
import torch.nn as nn
from typing import Optional


class Decoder(nn.Module):
    """
    LSTM-based decoder with attention mechanism.
    
    The decoder generates output sequences one token at a time,
    using attention to focus on relevant encoder outputs.
    
    Architecture:
        Input Token [batch_size]
        → Embedding [batch_size, embedding_dim]
        → Attention Context [batch_size, hidden_dim]
        → Concatenate [embedding, context]
        → LSTM [batch_size, hidden_dim]
        → Linear Projection [batch_size, vocab_size]
        → Output Logits
    
    Args:
        vocab_size (int): Size of vocabulary (10004)
        embedding_dim (int): Dimension of embeddings (256)
        hidden_dim (int): Dimension of LSTM hidden state (512)
        num_layers (int): Number of LSTM layers (2)
        dropout (float): Dropout probability (0.1)
        attention (nn.Module): Attention mechanism
        pad_idx (int): Index of padding token (0)
        
    Inputs (per timestep):
        input_token (torch.Tensor): Input token [batch_size]
        hidden (torch.Tensor): Hidden state [num_layers, batch_size, hidden_dim]
        cell (torch.Tensor): Cell state [num_layers, batch_size, hidden_dim]
        encoder_outputs (torch.Tensor): All encoder states [batch_size, src_len, hidden_dim]
        mask (torch.Tensor, optional): Padding mask [batch_size, src_len]
        
    Outputs:
        output (torch.Tensor): Output logits [batch_size, vocab_size]
        hidden (torch.Tensor): New hidden state [num_layers, batch_size, hidden_dim]
        cell (torch.Tensor): New cell state [num_layers, batch_size, hidden_dim]
        attention_weights (torch.Tensor): Attention weights [batch_size, src_len]
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        attention: nn.Module,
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
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        # Attention mechanism
        self.attention = attention
        
        # LSTM input: concatenation of embedding and attention context
        # input_size = embedding_dim + hidden_dim
        self.lstm = nn.LSTM(
            input_size=embedding_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output projection: hidden_dim -> vocab_size
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        
        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for one decoding step.
        
        Args:
            input_token: [batch_size] - Current input token
            hidden: [num_layers, batch_size, hidden_dim] - LSTM hidden state
            cell: [num_layers, batch_size, hidden_dim] - LSTM cell state
            encoder_outputs: [batch_size, src_len, hidden_dim] - Encoder outputs
            mask: [batch_size, src_len] - Padding mask (optional)
            
        Returns:
            output: [batch_size, vocab_size] - Output logits
            hidden: [num_layers, batch_size, hidden_dim] - New hidden state
            cell: [num_layers, batch_size, hidden_dim] - New cell state
            attention_weights: [batch_size, src_len] - Attention weights
        """
        # input_token: [batch_size]
        # hidden: [num_layers, batch_size, hidden_dim]
        # cell: [num_layers, batch_size, hidden_dim]
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        
        batch_size = input_token.size(0)
        
        # 1. Embed the input token
        # embedded: [batch_size, embedding_dim]
        embedded = self.embedding(input_token)
        embedded = self.dropout_layer(embedded)
        
        # 2. Compute attention using last layer's hidden state
        # hidden: [num_layers, batch_size, hidden_dim]
        # We need: [batch_size, hidden_dim]
        # Extract last layer's hidden state
        decoder_hidden_for_attention = hidden[-1]  # [batch_size, hidden_dim]
        
        # context: [batch_size, hidden_dim]
        # attention_weights: [batch_size, src_len]
        context, attention_weights = self.attention(
            encoder_outputs,
            decoder_hidden_for_attention,
            mask
        )
        
        # 3. Concatenate embedding and context
        # lstm_input: [batch_size, embedding_dim + hidden_dim]
        lstm_input = torch.cat([embedded, context], dim=1)
        
        # 4. Add sequence dimension for LSTM
        # lstm_input: [batch_size, 1, embedding_dim + hidden_dim]
        lstm_input = lstm_input.unsqueeze(1)
        
        # 5. Pass through LSTM
        # lstm_output: [batch_size, 1, hidden_dim]
        # hidden: [num_layers, batch_size, hidden_dim]
        # cell: [num_layers, batch_size, hidden_dim]
        lstm_output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        
        # 6. Remove sequence dimension
        # lstm_output: [batch_size, hidden_dim]
        lstm_output = lstm_output.squeeze(1)
        
        # 7. Project to vocabulary size
        # output: [batch_size, vocab_size]
        output = self.output_projection(lstm_output)
        
        return output, hidden, cell, attention_weights
    
    def init_weights(self):
        """
        Initialize weights using Xavier uniform initialization.
        """
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # Ensure padding embedding is zero
        with torch.no_grad():
            self.embedding.weight[self.pad_idx].fill_(0)


def create_decoder_from_config(config, vocab, attention):
    """
    Factory function to create Decoder from config, vocabulary, and attention.
    
    Args:
        config: Config object from load_config()
        vocab: Vocabulary object from Vocabulary.load()
        attention: Attention module (from create_attention_from_config)
        
    Returns:
        Decoder: Configured decoder module
        
    Example:
        >>> from src.config import load_config
        >>> from src.data.preprocessing import Vocabulary
        >>> from src.models.attention import create_attention_from_config
        >>> from src.models.decoder import create_decoder_from_config
        >>> 
        >>> config = load_config('config.yaml')
        >>> vocab = Vocabulary.load('data/processed/vocab.pkl')
        >>> attention = create_attention_from_config(config, 'bahdanau')
        >>> decoder = create_decoder_from_config(config, vocab, attention)
    """
    decoder = Decoder(
        vocab_size=len(vocab),
        embedding_dim=config.model.embedding_dim,
        hidden_dim=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        attention=attention,
        pad_idx=vocab.pad_idx
    )
    
    # Initialize weights
    decoder.init_weights()
    
    return decoder


if __name__ == "__main__":
    """
    Test the decoder with real encoder outputs and attention
    """
    print("=" * 60)
    print("DECODER MODULE TEST")
    print("=" * 60)
    
    # Import Phase 1 and Phase 2 components
    from pathlib import Path
    import sys
    
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    from src.config import load_config
    from src.data.preprocessing import Vocabulary
    from src.data.dataset import create_dataloaders
    from src.utils.device import get_device
    from src.models.encoder import create_encoder_from_config
    from src.models.attention import create_attention_from_config
    
    # Load configuration
    config = load_config('config.yaml')
    print(f"✅ Config loaded")
    
    # Load vocabulary
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    print(f"✅ Vocabulary loaded: {len(vocab)} words")
    
    # Create attention
    attention = create_attention_from_config(config, 'bahdanau')
    print(f"✅ Attention created")
    
    # Create decoder
    decoder = create_decoder_from_config(config, vocab, attention)
    print(f"✅ Decoder created:")
    print(f"   - Input: vocab_size={len(vocab)}")
    print(f"   - Embedding: {config.model.embedding_dim}D")
    print(f"   - Hidden: {config.model.hidden_dim}D")
    print(f"   - Layers: {config.model.num_layers}")
    print(f"   - Dropout: {config.model.dropout}")
    
    # Move to device
    force_device = config.device.force if hasattr(config, 'device') else None
    device = get_device(force_device)
    decoder = decoder.to(device)
    print(f"✅ Decoder moved to device: {device}")
    
    # Create encoder for testing
    encoder = create_encoder_from_config(config, vocab)
    encoder = encoder.to(device)
    encoder.eval()
    
    # Get a batch from DataLoader
    train_loader, _, _ = create_dataloaders(config, vocab)
    inputs, input_lengths, outputs, output_lengths = next(iter(train_loader))
    inputs = inputs.to(device)
    input_lengths = input_lengths.to(device)
    outputs = outputs.to(device)
    
    print(f"\n✅ Got batch from DataLoader:")
    print(f"   - inputs shape: {inputs.shape}")
    print(f"   - outputs shape: {outputs.shape}")
    
    # Get encoder outputs
    with torch.no_grad():
        encoder_outputs, hidden, cell = encoder(inputs, input_lengths)
    
    print(f"\n✅ Encoder outputs:")
    print(f"   - encoder_outputs shape: {encoder_outputs.shape}")
    print(f"   - hidden shape: {hidden.shape}")
    print(f"   - cell shape: {cell.shape}")
    
    # Create padding mask
    mask = (inputs == vocab.pad_idx)
    
    # Test decoder with first token (SOS token)
    # outputs[:, 0] should all be SOS tokens
    first_token = outputs[:, 0]
    print(f"\n✅ First decoder input:")
    print(f"   - first_token shape: {first_token.shape}")
    print(f"   - All SOS tokens: {(first_token == vocab.sos_idx).all().item()}")
    
    # Forward pass through decoder
    decoder.eval()
    with torch.no_grad():
        output, new_hidden, new_cell, attn_weights = decoder(
            first_token,
            hidden,
            cell,
            encoder_outputs,
            mask
        )
    
    print(f"\n✅ Decoder forward pass successful:")
    print(f"   - output shape: {output.shape}")
    print(f"   - new_hidden shape: {new_hidden.shape}")
    print(f"   - new_cell shape: {new_cell.shape}")
    print(f"   - attention_weights shape: {attn_weights.shape}")
    
    # Verify shapes
    batch_size = config.training.batch_size
    vocab_size = len(vocab)
    hidden_dim = config.model.hidden_dim
    num_layers = config.model.num_layers
    src_len = inputs.shape[1]
    
    assert output.shape == (batch_size, vocab_size), \
        f"output shape mismatch: {output.shape}"
    assert new_hidden.shape == (num_layers, batch_size, hidden_dim), \
        f"hidden shape mismatch: {new_hidden.shape}"
    assert new_cell.shape == (num_layers, batch_size, hidden_dim), \
        f"cell shape mismatch: {new_cell.shape}"
    assert attn_weights.shape == (batch_size, src_len), \
        f"attention_weights shape mismatch: {attn_weights.shape}"
    
    print("\n✅ All shape assertions passed!")
    
    # Check output properties
    # Output should be logits (can be any real number)
    print(f"\n📊 Output Statistics:")
    print(f"   - Output min: {output.min().item():.4f}")
    print(f"   - Output max: {output.max().item():.4f}")
    print(f"   - Output mean: {output.mean().item():.4f}")
    
    # Get predictions
    predictions = output.argmax(dim=-1)
    print(f"\n📊 Predictions (first 10):")
    print(f"   - Token IDs: {predictions[:10].cpu().tolist()}")
    print(f"   - All in vocab range: {((predictions >= 0) & (predictions < vocab_size)).all().item()}")
    
    # Check for NaN or Inf
    assert not torch.isnan(output).any(), "output contains NaN"
    assert not torch.isinf(output).any(), "output contains Inf"
    print("✅ No NaN or Inf values detected!")
    
    # Test multi-step decoding (teacher forcing)
    print("\n" + "=" * 60)
    print("TESTING MULTI-STEP DECODING (TEACHER FORCING)")
    print("=" * 60)
    
    max_steps = min(5, outputs.shape[1])
    print(f"Testing {max_steps} decoding steps...")
    
    current_hidden = hidden
    current_cell = cell
    all_outputs = []
    
    decoder.eval()
    with torch.no_grad():
        for t in range(max_steps):
            # Use ground truth token (teacher forcing)
            current_token = outputs[:, t]
            
            # Decode
            step_output, current_hidden, current_cell, step_attn = decoder(
                current_token,
                current_hidden,
                current_cell,
                encoder_outputs,
                mask
            )
            
            all_outputs.append(step_output)
            
            print(f"  Step {t+1}: ✅ output shape {step_output.shape}")
    
    # Stack all outputs
    all_outputs = torch.stack(all_outputs, dim=1)
    print(f"\n✅ All outputs stacked: {all_outputs.shape}")
    print(f"   Expected: [{batch_size}, {max_steps}, {vocab_size}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in decoder.parameters())
    trainable_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Statistics:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    print("\n" + "=" * 60)
    print("🎉 DECODER TEST PASSED - READY FOR SEQ2SEQ!")
    print("=" * 60)
