"""
Visualize attention for sample conversations.

Usage:
    python scripts/visualize_attention.py
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path
import numpy as np
from nltk.tokenize import word_tokenize

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config
from src.utils.device import get_device
from src.training.visualization import visualize_sample_attention


def generate_with_attention(model, src, src_lengths, vocab, device):
    """
    Generate response and capture attention weights.
    
    Args:
        model: Trained model
        src: Source tensor [batch_size, src_len]
        src_lengths: Source lengths [batch_size]
        vocab: Vocabulary
        device: Device
    
    Returns:
        predictions: Generated tokens [batch_size, trg_len]
        all_attention: List of attention weights per step
    """
    model.eval()
    with torch.no_grad():
        # Encode
        encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
        
        # Prepare decoder input
        batch_size = src.size(0)
        decoder_input = torch.full((batch_size,), vocab.sos_idx, dtype=torch.long).to(device)
        
        # Generation loop
        predictions = []
        all_attention = []
        
        for t in range(model.max_length):
            # Decode step
            output, hidden, cell, attention_weights = model.decoder(
                decoder_input, hidden, cell, encoder_outputs
            )
            
            # Save attention
            all_attention.append(attention_weights.cpu().numpy())
            
            # Get prediction
            pred = output.argmax(1)
            predictions.append(pred.unsqueeze(1))
            
            # Check for EOS
            if (pred == vocab.eos_idx).all():
                break
            
            decoder_input = pred
        
        predictions = torch.cat(predictions, dim=1)
        
        # Stack attention weights [batch, trg_len, src_len]
        all_attention = np.stack(all_attention, axis=1)
    
    return predictions, all_attention


def visualize_samples(model, vocab, device, samples=None):
    """
    Visualize attention for sample inputs.
    
    Args:
        model: Trained model
        vocab: Vocabulary
        device: Device
        samples: List of input strings (None for defaults)
    """
    if samples is None:
        samples = [
            "hello how are you",
            "what is your name",
            "where are you from",
            "thank you very much",
            "see you tomorrow"
        ]
    
    print("🎨 Generating attention visualizations...")
    print()
    
    plots_dir = Path('plots/attention')
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    for idx, input_text in enumerate(samples):
        print(f"Sample {idx + 1}/{len(samples)}: {input_text}")
        
        # Tokenize and encode
        tokens = word_tokenize(input_text.lower())
        token_ids = vocab.encode(tokens, add_sos=False, add_eos=True)
        
        # Create tensors
        src = torch.tensor([token_ids], dtype=torch.long).to(device)
        src_lengths = torch.tensor([len(token_ids)], dtype=torch.long).to(device)
        
        # Generate with attention
        predictions, attention_weights = generate_with_attention(
            model, src, src_lengths, vocab, device
        )
        
        # Decode prediction
        pred_ids = predictions[0].cpu().tolist()
        pred_tokens = vocab.decode(pred_ids, remove_special=True)
        
        print(f"   Input:  {' '.join(tokens)}")
        print(f"   Output: {' '.join(pred_tokens)}")
        
        # Prepare tokens for visualization
        src_tokens = tokens + ['<EOS>']
        trg_tokens = pred_tokens + ['<EOS>']
        
        # Get attention for this sample
        attn = attention_weights[0, :len(trg_tokens), :len(src_tokens)]
        
        # Plot
        save_path = plots_dir / f'attention_sample_{idx + 1}.png'
        visualize_sample_attention(
            model, src_tokens, trg_tokens, attn, save_path=save_path
        )
        print(f"   ✅ Saved: {save_path}")
        print()
    
    print(f"✅ All attention visualizations saved to {plots_dir}/")


def main():
    # Load config and vocab
    print("Loading model...")
    config = load_config('config.yaml')
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    device = get_device()
    
    # Create model
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    model = model.to(device)
    
    # Load checkpoint
    checkpoint_path = Path('checkpoints/best_model.pt')
    if not checkpoint_path.exists():
        print("❌ No checkpoint found. Train model first.")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded model from {checkpoint_path}")
    print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"   Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    print()
    
    # Visualize samples
    visualize_samples(model, vocab, device)


if __name__ == '__main__':
    main()
