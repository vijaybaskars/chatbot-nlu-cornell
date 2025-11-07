"""
Seq2Seq model that combines Encoder, Attention, and Decoder
"""
import torch
import torch.nn as nn
from typing import Optional
import random


class Seq2Seq(nn.Module):
    """
    Complete Sequence-to-Sequence model with attention.
    
    Combines:
    - Encoder: Processes input sequence
    - Attention: Focuses on relevant input parts
    - Decoder: Generates output sequence
    
    Supports two modes:
    1. Training mode: Uses teacher forcing
    2. Inference mode: Autoregressive generation
    
    Args:
        encoder (nn.Module): Encoder module
        decoder (nn.Module): Decoder module
        sos_idx (int): Start-of-sequence token index
        eos_idx (int): End-of-sequence token index
        pad_idx (int): Padding token index
        max_length (int): Maximum generation length (default: 50)
        
    Inputs (Training):
        src (torch.Tensor): Source sequences [batch_size, src_len]
        src_lengths (torch.Tensor): Source lengths [batch_size]
        trg (torch.Tensor): Target sequences [batch_size, trg_len]
        teacher_forcing_ratio (float): Probability of using teacher forcing
        
    Inputs (Inference):
        src (torch.Tensor): Source sequences [batch_size, src_len]
        src_lengths (torch.Tensor): Source lengths [batch_size]
        max_length (int): Maximum generation length
        
    Outputs:
        outputs (torch.Tensor): Output logits [batch_size, trg_len, vocab_size]
        attention_weights (torch.Tensor): Attention weights [batch_size, trg_len, src_len]
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        sos_idx: int,
        eos_idx: int,
        pad_idx: int,
        max_length: int = 50
    ):
        super().__init__()
        
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx
        self.max_length = max_length
        
        # Verify encoder and decoder are compatible
        assert encoder.hidden_dim == decoder.hidden_dim, \
            "Encoder and decoder must have same hidden_dim"
        assert encoder.num_layers == decoder.num_layers, \
            "Encoder and decoder must have same num_layers"
    
    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        trg: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.5
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through seq2seq model.
        
        Training mode (trg is provided):
            Uses teacher forcing with given probability
            
        Inference mode (trg is None):
            Generates sequences autoregressively
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Source lengths [batch_size]
            trg: Target sequences [batch_size, trg_len] (None for inference)
            teacher_forcing_ratio: Probability of using teacher forcing (training only)
            
        Returns:
            outputs: Output logits [batch_size, trg_len, vocab_size]
            attention_weights: Attention weights [batch_size, trg_len, src_len]
        """
        if trg is not None:
            return self._forward_train(src, src_lengths, trg, teacher_forcing_ratio)
        else:
            return self._forward_inference(src, src_lengths)
    
    def _forward_train(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        trg: torch.Tensor,
        teacher_forcing_ratio: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass with teacher forcing.
        
        Args:
            src: [batch_size, src_len]
            src_lengths: [batch_size]
            trg: [batch_size, trg_len]
            teacher_forcing_ratio: Probability of using ground truth
            
        Returns:
            outputs: [batch_size, trg_len, vocab_size]
            attention_weights: [batch_size, trg_len, src_len]
        """
        batch_size = src.size(0)
        trg_len = trg.size(1)
        vocab_size = self.decoder.vocab_size
        device = src.device
        
        # 1. Encode source sequence
        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)
        
        # 2. Create padding mask for attention
        # mask must match encoder_outputs shape after packing/unpacking
        # encoder_outputs: [batch_size, actual_src_len, hidden_dim]
        actual_src_len = encoder_outputs.size(1)
        
        # Create mask based on actual encoder output length
        mask = (src[:, :actual_src_len] == self.pad_idx)
        
        # 3. Initialize output tensors
        # Use actual_src_len from encoder outputs, not original src length
        outputs = torch.zeros(batch_size, trg_len, vocab_size, device=device)
        attention_weights = torch.zeros(batch_size, trg_len, actual_src_len, device=device)
        
        # 4. First input is SOS token
        decoder_input = trg[:, 0]  # Should be all SOS tokens
        
        # 5. Decode step by step
        for t in range(1, trg_len):
            # Decode one step
            output, hidden, cell, attn_weights = self.decoder(
                decoder_input,
                hidden,
                cell,
                encoder_outputs,
                mask
            )
            
            # Store outputs
            outputs[:, t] = output
            attention_weights[:, t] = attn_weights
            
            # Decide whether to use teacher forcing
            use_teacher_forcing = random.random() < teacher_forcing_ratio
            
            # Get next input
            if use_teacher_forcing:
                # Use ground truth
                decoder_input = trg[:, t]
            else:
                # Use model's prediction
                decoder_input = output.argmax(dim=1)
        
        return outputs, attention_weights
    
    def _forward_inference(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        max_length: Optional[int] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Inference forward pass with autoregressive generation.
        
        Generates sequences token by token until:
        - EOS token is generated, or
        - Maximum length is reached
        
        Args:
            src: [batch_size, src_len]
            src_lengths: [batch_size]
            max_length: Maximum generation length (uses self.max_length if None)
            
        Returns:
            outputs: [batch_size, generated_len, vocab_size]
            attention_weights: [batch_size, generated_len, src_len]
        """
        if max_length is None:
            max_length = self.max_length
        
        batch_size = src.size(0)
        vocab_size = self.decoder.vocab_size
        device = src.device
        
        # 1. Encode source sequence
        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)
        
        # 2. Create padding mask
        # mask must match encoder_outputs shape
        actual_src_len = encoder_outputs.size(1)
        mask = (src[:, :actual_src_len] == self.pad_idx)
        
        # 3. Initialize with SOS token
        decoder_input = torch.full((batch_size,), self.sos_idx, dtype=torch.long, device=device)
        
        # 4. Storage for outputs
        outputs_list = []
        attention_list = []
        
        # 5. Track which sequences have finished (generated EOS)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        # 6. Generate tokens autoregressively
        for t in range(max_length):
            # Decode one step
            output, hidden, cell, attn_weights = self.decoder(
                decoder_input,
                hidden,
                cell,
                encoder_outputs,
                mask
            )
            
            # Store outputs
            outputs_list.append(output)
            attention_list.append(attn_weights)
            
            # Get predictions
            predictions = output.argmax(dim=1)
            
            # Check for EOS tokens
            finished = finished | (predictions == self.eos_idx)
            
            # If all sequences finished, stop
            if finished.all():
                break
            
            # Next input is current prediction
            # For finished sequences, keep feeding EOS (or PAD)
            decoder_input = predictions
            decoder_input[finished] = self.eos_idx
        
        # 7. Stack outputs
        # outputs: [batch_size, generated_len, vocab_size]
        outputs = torch.stack(outputs_list, dim=1)
        
        # attention_weights: [batch_size, generated_len, src_len]
        attention_weights = torch.stack(attention_list, dim=1)
        
        return outputs, attention_weights
    
    def generate(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor,
        max_length: Optional[int] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Generate output sequences (convenience method for inference).
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Source lengths [batch_size]
            max_length: Maximum generation length
            return_attention: Whether to return attention weights
            
        Returns:
            predictions: Generated token IDs [batch_size, generated_len]
            attention_weights: (optional) [batch_size, generated_len, src_len]
        """
        self.eval()
        with torch.no_grad():
            outputs, attention_weights = self._forward_inference(src, src_lengths, max_length)
            predictions = outputs.argmax(dim=-1)
        
        if return_attention:
            return predictions, attention_weights
        return predictions


def create_seq2seq_from_config(config, vocab, encoder, decoder):
    """
    Factory function to create Seq2Seq model from config.
    
    Args:
        config: Config object from load_config()
        vocab: Vocabulary object from Vocabulary.load()
        encoder: Encoder module
        decoder: Decoder module
        
    Returns:
        Seq2Seq: Complete seq2seq model
        
    Example:
        >>> from src.config import load_config
        >>> from src.data.preprocessing import Vocabulary
        >>> from src.models.encoder import create_encoder_from_config
        >>> from src.models.attention import create_attention_from_config
        >>> from src.models.decoder import create_decoder_from_config
        >>> from src.models.seq2seq import create_seq2seq_from_config
        >>> 
        >>> config = load_config('config.yaml')
        >>> vocab = Vocabulary.load('data/processed/vocab.pkl')
        >>> 
        >>> encoder = create_encoder_from_config(config, vocab)
        >>> attention = create_attention_from_config(config, 'bahdanau')
        >>> decoder = create_decoder_from_config(config, vocab, attention)
        >>> 
        >>> model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    """
    # Get max_length from config if available, otherwise use default
    max_length = getattr(config.data, 'max_length', 50)
    
    model = Seq2Seq(
        encoder=encoder,
        decoder=decoder,
        sos_idx=vocab.sos_idx,
        eos_idx=vocab.eos_idx,
        pad_idx=vocab.pad_idx,
        max_length=max_length
    )
    
    return model


if __name__ == "__main__":
    """
    Test complete Seq2Seq model
    """
    print("=" * 60)
    print("SEQ2SEQ MODEL TEST")
    print("=" * 60)
    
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
    from src.models.decoder import create_decoder_from_config
    
    # Load components
    config = load_config('config.yaml')
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    print(f"✅ Config and vocab loaded")
    
    # Create model components
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    print(f"✅ Encoder, attention, decoder created")
    
    # Create seq2seq model
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    print(f"✅ Seq2Seq model created")
    
    # Move to device
    force_device = config.device.force if hasattr(config, 'device') else None
    device = get_device(force_device)
    model = model.to(device)
    print(f"✅ Model moved to device: {device}")
    
    # Get data
    train_loader, _, _ = create_dataloaders(config, vocab)
    inputs, input_lengths, outputs, output_lengths = next(iter(train_loader))
    inputs = inputs.to(device)
    input_lengths = input_lengths.to(device)
    outputs = outputs.to(device)
    
    print(f"\n✅ Got batch:")
    print(f"   - inputs: {inputs.shape}")
    print(f"   - outputs: {outputs.shape}")
    
    # Test training mode
    print("\n" + "=" * 60)
    print("TESTING TRAINING MODE (TEACHER FORCING)")
    print("=" * 60)
    
    model.train()
    logits, attn = model(
        inputs,
        input_lengths,
        outputs,
        teacher_forcing_ratio=0.5
    )
    
    print(f"✅ Training forward pass:")
    print(f"   - logits shape: {logits.shape}")
    print(f"   - attention shape: {attn.shape}")
    
    batch_size = inputs.size(0)
    trg_len = outputs.size(1)
    vocab_size = len(vocab)
    
    assert logits.shape == (batch_size, trg_len, vocab_size)
    assert attn.shape == (batch_size, trg_len, inputs.size(1))
    print("✅ Shape assertions passed!")
    
    # Test inference mode
    print("\n" + "=" * 60)
    print("TESTING INFERENCE MODE (GENERATION)")
    print("=" * 60)
    
    model.eval()
    with torch.no_grad():
        gen_logits, gen_attn = model(
            inputs,
            input_lengths,
            trg=None  # Inference mode
        )
    
    print(f"✅ Inference forward pass:")
    print(f"   - generated logits shape: {gen_logits.shape}")
    print(f"   - generated attention shape: {gen_attn.shape}")
    
    # Test generate method
    predictions = model.generate(inputs, input_lengths, max_length=10)
    print(f"\n✅ Generate method:")
    print(f"   - predictions shape: {predictions.shape}")
    print(f"   - Sample predictions (first sequence):")
    print(f"     {predictions[0].cpu().tolist()}")
    
    # Decode sample
    sample_tokens = vocab.decode(predictions[0].cpu().tolist(), remove_special=True)
    print(f"   - Decoded: {' '.join(sample_tokens[:10])}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Complete Model Statistics:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Model size: {total_params * 4 / 1024 / 1024:.2f} MB")
    
    # Component breakdown
    encoder_params = sum(p.numel() for p in encoder.parameters())
    decoder_params = sum(p.numel() for p in decoder.parameters())
    print(f"\n📊 Component Breakdown:")
    print(f"   - Encoder: {encoder_params:,} params ({encoder_params/total_params*100:.1f}%)")
    print(f"   - Decoder: {decoder_params:,} params ({decoder_params/total_params*100:.1f}%)")
    
    print("\n" + "=" * 60)
    print("🎉 SEQ2SEQ TEST PASSED - READY FOR TRAINING!")
    print("=" * 60)
