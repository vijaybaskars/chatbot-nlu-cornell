"""
Attention mechanism for Seq2Seq model
Implements Bahdanau (additive) attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """
    Bahdanau attention mechanism (additive attention).
    
    Reference: "Neural Machine Translation by Jointly Learning to Align and Translate"
    Bahdanau et al., 2015
    
    Architecture:
        score(h_t, h_s) = v^T * tanh(W_q * h_t + W_k * h_s)
        
        where:
        - h_t: decoder hidden state (query) [batch_size, hidden_dim]
        - h_s: encoder hidden states (keys) [batch_size, src_len, hidden_dim]
        - W_q, W_k: learned projection matrices
        - v: learned attention vector
        
    The attention weights are computed as:
        alpha = softmax(score)
        
    And the context vector is:
        context = sum(alpha * encoder_outputs)
    
    Args:
        hidden_dim (int): Dimension of hidden states (512)
        
    Inputs:
        encoder_outputs (torch.Tensor): All encoder hidden states [batch_size, src_len, hidden_dim]
        decoder_hidden (torch.Tensor): Current decoder hidden state [batch_size, hidden_dim]
        mask (torch.Tensor, optional): Padding mask [batch_size, src_len]
        
    Outputs:
        context (torch.Tensor): Context vector [batch_size, hidden_dim]
        attention_weights (torch.Tensor): Attention weights [batch_size, src_len]
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Query projection: projects decoder hidden state
        self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
        # Key projection: projects encoder hidden states
        self.key_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
        # Attention vector: combines query and key projections
        self.attention_vector = nn.Linear(hidden_dim, 1, bias=False)
        
    def forward(
        self,
        encoder_outputs: torch.Tensor,
        decoder_hidden: torch.Tensor,
        mask: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention context vector and weights.
        
        Args:
            encoder_outputs: [batch_size, src_len, hidden_dim]
            decoder_hidden: [batch_size, hidden_dim]
            mask: [batch_size, src_len] - True for padding positions
            
        Returns:
            context: [batch_size, hidden_dim]
            attention_weights: [batch_size, src_len]
        """
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        # decoder_hidden: [batch_size, hidden_dim]
        
        batch_size = encoder_outputs.size(0)
        src_len = encoder_outputs.size(1)
        
        # 1. Project decoder hidden state (query)
        # query: [batch_size, hidden_dim]
        query = self.query_projection(decoder_hidden)
        
        # 2. Project encoder outputs (keys)
        # keys: [batch_size, src_len, hidden_dim]
        keys = self.key_projection(encoder_outputs)
        
        # 3. Broadcast query to match keys shape
        # query: [batch_size, 1, hidden_dim]
        query = query.unsqueeze(1)
        
        # 4. Compute attention scores
        # energy: [batch_size, src_len, hidden_dim]
        energy = torch.tanh(query + keys)
        
        # 5. Project to scalar scores
        # attention_scores: [batch_size, src_len, 1]
        attention_scores = self.attention_vector(energy)
        
        # 6. Remove last dimension
        # attention_scores: [batch_size, src_len]
        attention_scores = attention_scores.squeeze(-1)
        
        # 7. Apply mask (if provided) to ignore padding positions
        if mask is not None:
            # mask: [batch_size, src_len]
            # Set padding positions to large negative value
            attention_scores = attention_scores.masked_fill(mask, -1e10)
        
        # 8. Compute attention weights using softmax
        # attention_weights: [batch_size, src_len]
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # 9. Compute context vector as weighted sum of encoder outputs
        # attention_weights: [batch_size, 1, src_len]
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        # context: [batch_size, 1, hidden_dim]
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        )
        
        # 10. Remove middle dimension
        # context: [batch_size, hidden_dim]
        context = context.squeeze(1)
        
        return context, attention_weights


class LuongAttention(nn.Module):
    """
    Luong attention mechanism (multiplicative attention).
    
    Reference: "Effective Approaches to Attention-based Neural Machine Translation"
    Luong et al., 2015
    
    This is an alternative to Bahdanau attention.
    Uses: score(h_t, h_s) = h_t^T * W * h_s
    
    Generally simpler and faster than Bahdanau attention.
    
    Args:
        hidden_dim (int): Dimension of hidden states
        
    Inputs/Outputs: Same as BahdanauAttention
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Attention weight matrix
        self.attention_weight = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
    def forward(
        self,
        encoder_outputs: torch.Tensor,
        decoder_hidden: torch.Tensor,
        mask: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention context vector and weights.
        
        Args:
            encoder_outputs: [batch_size, src_len, hidden_dim]
            decoder_hidden: [batch_size, hidden_dim]
            mask: [batch_size, src_len] - True for padding positions
            
        Returns:
            context: [batch_size, hidden_dim]
            attention_weights: [batch_size, src_len]
        """
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        # decoder_hidden: [batch_size, hidden_dim]
        
        batch_size = encoder_outputs.size(0)
        src_len = encoder_outputs.size(1)
        
        # 1. Project decoder hidden state
        # query: [batch_size, hidden_dim]
        query = self.attention_weight(decoder_hidden)
        
        # 2. Compute attention scores using dot product
        # query: [batch_size, hidden_dim, 1]
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        # attention_scores: [batch_size, src_len]
        attention_scores = torch.bmm(
            encoder_outputs,
            query.unsqueeze(2)
        ).squeeze(2)
        
        # 3. Apply mask (if provided)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask, -1e10)
        
        # 4. Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # 5. Compute context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)
        
        return context, attention_weights


def create_attention_from_config(config, attention_type='bahdanau'):
    """
    Factory function to create attention mechanism from config.
    
    Args:
        config: Config object from load_config()
        attention_type: 'bahdanau' or 'luong'
        
    Returns:
        Attention module (BahdanauAttention or LuongAttention)
        
    Example:
        >>> from src.config import load_config
        >>> config = load_config('config.yaml')
        >>> attention = create_attention_from_config(config, 'bahdanau')
    """
    hidden_dim = config.model.hidden_dim
    
    if attention_type.lower() == 'bahdanau':
        return BahdanauAttention(hidden_dim)
    elif attention_type.lower() == 'luong':
        return LuongAttention(hidden_dim)
    else:
        raise ValueError(f"Unknown attention type: {attention_type}. Use 'bahdanau' or 'luong'")


if __name__ == "__main__":
    """
    Test attention mechanism with encoder outputs
    """
    print("=" * 60)
    print("ATTENTION MECHANISM TEST")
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
    
    # Load configuration
    config = load_config('config.yaml')
    print(f"✅ Config loaded")
    
    # Load vocabulary
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    print(f"✅ Vocabulary loaded: {len(vocab)} words")
    
    # Create attention mechanism
    attention = create_attention_from_config(config, 'bahdanau')
    print(f"✅ Bahdanau attention created:")
    print(f"   - Hidden dim: {config.model.hidden_dim}")
    
    # Move to device
    force_device = config.device.force if hasattr(config, 'device') else None
    device = get_device(force_device)
    attention = attention.to(device)
    print(f"✅ Attention moved to device: {device}")
    
    # Create encoder to get real encoder outputs
    encoder = create_encoder_from_config(config, vocab)
    encoder = encoder.to(device)
    encoder.eval()
    print(f"✅ Encoder created for testing")
    
    # Get a batch from DataLoader
    train_loader, _, _ = create_dataloaders(config, vocab)
    inputs, input_lengths, _, _ = next(iter(train_loader))
    inputs = inputs.to(device)
    input_lengths = input_lengths.to(device)
    
    print(f"\n✅ Got batch from DataLoader:")
    print(f"   - inputs shape: {inputs.shape}")
    
    # Get encoder outputs
    with torch.no_grad():
        encoder_outputs, hidden, cell = encoder(inputs, input_lengths)
    
    print(f"\n✅ Encoder outputs:")
    print(f"   - encoder_outputs shape: {encoder_outputs.shape}")
    print(f"   - hidden shape: {hidden.shape}")
    
    # Use last layer's hidden state as decoder hidden (for testing)
    # hidden: [num_layers, batch_size, hidden_dim]
    # decoder_hidden: [batch_size, hidden_dim]
    decoder_hidden = hidden[-1]  # Last layer
    
    print(f"\n✅ Decoder hidden (from encoder last layer):")
    print(f"   - decoder_hidden shape: {decoder_hidden.shape}")
    
    # Create padding mask
    # mask: [batch_size, src_len] - True where input is padding
    mask = (inputs == vocab.pad_idx)
    print(f"\n✅ Padding mask created:")
    print(f"   - mask shape: {mask.shape}")
    print(f"   - Padding positions: {mask.sum().item()} / {mask.numel()}")
    
    # Forward pass through attention
    attention.eval()
    with torch.no_grad():
        context, attention_weights = attention(
            encoder_outputs,
            decoder_hidden,
            mask
        )
    
    print(f"\n✅ Attention forward pass successful:")
    print(f"   - context shape: {context.shape}")
    print(f"   - attention_weights shape: {attention_weights.shape}")
    
    # Verify shapes
    batch_size = config.training.batch_size
    src_len = inputs.shape[1]
    hidden_dim = config.model.hidden_dim
    
    assert context.shape == (batch_size, hidden_dim), \
        f"context shape mismatch: {context.shape}"
    assert attention_weights.shape == (batch_size, src_len), \
        f"attention_weights shape mismatch: {attention_weights.shape}"
    
    print("\n✅ All shape assertions passed!")
    
    # Check attention weights properties
    # 1. Should sum to 1 (approximately)
    weights_sum = attention_weights.sum(dim=1)
    assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-5), \
        f"Attention weights don't sum to 1: {weights_sum}"
    print("✅ Attention weights sum to 1.0")
    
    # 2. Should be between 0 and 1
    assert (attention_weights >= 0).all() and (attention_weights <= 1).all(), \
        "Attention weights not in [0, 1]"
    print("✅ Attention weights in range [0, 1]")
    
    # 3. Padding positions should have near-zero attention
    padded_attention = attention_weights[mask]
    if len(padded_attention) > 0:
        max_padded_attention = padded_attention.max().item()
        print(f"✅ Max attention on padding: {max_padded_attention:.6f} (should be ~0)")
        assert max_padded_attention < 0.01, \
            f"Attention on padding too high: {max_padded_attention}"
    
    # Check for NaN or Inf
    assert not torch.isnan(context).any(), "context contains NaN"
    assert not torch.isinf(context).any(), "context contains Inf"
    assert not torch.isnan(attention_weights).any(), "attention_weights contains NaN"
    assert not torch.isinf(attention_weights).any(), "attention_weights contains Inf"
    print("✅ No NaN or Inf values detected!")
    
    # Count parameters
    total_params = sum(p.numel() for p in attention.parameters())
    trainable_params = sum(p.numel() for p in attention.parameters() if p.requires_grad)
    
    print(f"\n📊 Attention Statistics:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Model size: {total_params * 4 / 1024:.2f} KB (float32)")
    
    # Show attention distribution for first sequence
    print(f"\n📊 Sample Attention Distribution (first sequence):")
    first_weights = attention_weights[0].cpu()
    first_length = input_lengths[0].item()
    print(f"   - Sequence length: {first_length}")
    print(f"   - Attention weights (first 10): {first_weights[:10].tolist()}")
    print(f"   - Sum of weights: {first_weights.sum():.6f}")
    print(f"   - Max weight: {first_weights.max():.6f}")
    print(f"   - Min weight: {first_weights.min():.6f}")
    
    # Test Luong attention too
    print("\n" + "=" * 60)
    print("TESTING LUONG ATTENTION")
    print("=" * 60)
    
    luong_attention = create_attention_from_config(config, 'luong')
    luong_attention = luong_attention.to(device)
    luong_attention.eval()
    
    with torch.no_grad():
        luong_context, luong_weights = luong_attention(
            encoder_outputs,
            decoder_hidden,
            mask
        )
    
    print(f"✅ Luong attention forward pass successful:")
    print(f"   - context shape: {luong_context.shape}")
    print(f"   - attention_weights shape: {luong_weights.shape}")
    
    luong_params = sum(p.numel() for p in luong_attention.parameters())
    print(f"   - Parameters: {luong_params:,} (vs {total_params:,} for Bahdanau)")
    
    print("\n" + "=" * 60)
    print("🎉 ATTENTION TEST PASSED - READY FOR DECODER!")
    print("=" * 60)
