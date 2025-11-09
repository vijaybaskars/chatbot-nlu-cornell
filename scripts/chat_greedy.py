"""
Interactive chat interface for the seq2seq chatbot.

NOW WITH NUCLEUS SAMPLING for better, more diverse responses!

Usage:
    # Nucleus sampling (recommended - best quality)
    python scripts/chat.py
    
    # Greedy decoding (fast, deterministic)
    python scripts/chat.py --sampling greedy
    
    # Creative mode (more diverse)
    python scripts/chat.py --sampling creative
    
    # Beam search (slower, higher quality)
    python scripts/chat.py --beam-width 5
"""

import torch
import argparse
import sys
from pathlib import Path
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
from src.inference.beam_search import BeamSearchGenerator
from src.inference.sampling import combined_sampling, PRESETS


def load_model(checkpoint_path: str, device):
    """Load trained model from checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load config and vocab
    config = load_config('config.yaml')
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    
    # Create model
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, vocab, config


def generate_with_sampling(
    model,
    src: torch.Tensor,
    src_lengths: torch.Tensor,
    vocab,
    device,
    sampling_method: str = 'balanced',
    max_length: int = 20
) -> torch.Tensor:
    """
    Generate response using nucleus sampling.
    
    Args:
        model: Trained model
        src: Source tensor [batch_size, src_len]
        src_lengths: Source lengths
        vocab: Vocabulary
        device: Device
        sampling_method: 'greedy', 'balanced', 'creative', 'conservative', 'diverse'
        max_length: Maximum response length
    
    Returns:
        Generated token IDs [batch_size, gen_len]
    """
    model.eval()
    batch_size = src.size(0)
    
    with torch.no_grad():
        # Encode
        encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
        
        # Start with SOS token
        decoder_input = torch.full((batch_size,), vocab.sos_idx, dtype=torch.long).to(device)
        
        # Track generated tokens
        all_tokens = []
        generated_tokens_list = []  # For repetition penalty
        
        for t in range(max_length):
            # Decode step
            output, hidden, cell, _ = model.decoder(
                decoder_input, hidden, cell, encoder_outputs
            )
            
            # Get logits [batch_size, vocab_size]
            logits = output
            
            # Sample next token
            if sampling_method == 'greedy':
                next_token = logits.argmax(dim=-1)
            else:
                # Use nucleus sampling with repetition penalty
                if sampling_method in PRESETS:
                    params = PRESETS[sampling_method]
                else:
                    params = PRESETS['balanced']
                
                next_token = combined_sampling(
                    logits,
                    generated_tokens_list,
                    **params
                )
            
            all_tokens.append(next_token.unsqueeze(1))
            generated_tokens_list.append(next_token.item())
            
            # Check for EOS
            if (next_token == vocab.eos_idx).all():
                break
            
            decoder_input = next_token
        
        # Concatenate all tokens
        if all_tokens:
            predictions = torch.cat(all_tokens, dim=1)
        else:
            predictions = torch.tensor([[vocab.eos_idx]], device=device)
    
    return predictions


def generate_response(
    model,
    vocab,
    input_text: str,
    device,
    sampling_method: str = 'balanced',
    beam_width: int = 1,
    max_length: int = 20
) -> str:
    """
    Generate response for input text.
    
    Args:
        model: Trained model
        vocab: Vocabulary
        input_text: Input text
        device: Device
        sampling_method: Sampling strategy
        beam_width: Beam width (1 = no beam search)
        max_length: Maximum response length
    
    Returns:
        Response text
    """
    # Tokenize and encode
    tokens = word_tokenize(input_text.lower())
    token_ids = vocab.encode(tokens, add_sos=False, add_eos=True)
    
    # Create tensors
    src = torch.tensor([token_ids], dtype=torch.long).to(device)
    src_lengths = torch.tensor([len(token_ids)], dtype=torch.long).to(device)
    
    # Generate
    with torch.no_grad():
        if beam_width > 1:
            # Use beam search
            beam_generator = BeamSearchGenerator(
                model=model,
                vocab=vocab,
                beam_width=beam_width,
                max_length=max_length,
                device=device
            )
            outputs = beam_generator.generate(src, src_lengths)
            output_ids = outputs[0].cpu().tolist()
        else:
            # Use sampling
            outputs = generate_with_sampling(
                model, src, src_lengths, vocab, device,
                sampling_method=sampling_method,
                max_length=max_length
            )
            output_ids = outputs[0].cpu().tolist()
    
    # Decode
    output_tokens = vocab.decode(output_ids, remove_special=True)
    
    return ' '.join(output_tokens)


def interactive_chat(
    model,
    vocab,
    device,
    sampling_method: str = 'balanced',
    beam_width: int = 1
):
    """Run interactive chat loop."""
    mode_name = f"Beam Search (width={beam_width})" if beam_width > 1 else f"Nucleus Sampling ({sampling_method})"
    
    print("\n" + "="*60)
    print("🤖 Seq2Seq Chatbot - Interactive Mode")
    print("="*60)
    print(f"Mode: {mode_name}")
    print(f"Device: {device}")
    print(f"Vocabulary: {len(vocab):,} words")
    print("\nType 'quit', 'exit', or 'q' to exit")
    print("="*60 + "\n")
    
    conversation_history = []
    
    while True:
        try:
            # Get input
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Generate response
            response = generate_response(
                model, vocab, user_input, device,
                sampling_method=sampling_method,
                beam_width=beam_width
            )
            
            print(f"Bot: {response}\n")
            
            # Save to history
            conversation_history.append({
                'user': user_input,
                'bot': response
            })
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please try again.\n")
    
    # Print conversation summary
    if conversation_history:
        print("\n" + "="*60)
        print("📝 Conversation Summary")
        print("="*60)
        for idx, turn in enumerate(conversation_history, 1):
            print(f"{idx}. You: {turn['user']}")
            print(f"   Bot: {turn['bot']}")
        print("="*60)


def sample_chat(model, vocab, device, sampling_method: str = 'balanced', beam_width: int = 1):
    """Run sample conversations."""
    samples = [
        "hello",
        "how are you",
        "what is your name",
        "where are you from",
        "thank you",
    ]
    
    mode_name = f"Beam Search (width={beam_width})" if beam_width > 1 else f"Nucleus Sampling ({sampling_method})"
    
    print("\n" + "="*60)
    print("🎭 Sample Conversations")
    print("="*60)
    print(f"Mode: {mode_name}")
    print("="*60 + "\n")
    
    for sample in samples:
        response = generate_response(
            model, vocab, sample, device,
            sampling_method=sampling_method,
            beam_width=beam_width
        )
        print(f"You: {sample}")
        print(f"Bot: {response}\n")


def main():
    parser = argparse.ArgumentParser(description='Interactive chat with seq2seq chatbot')
    parser.add_argument(
        '--model',
        type=str,
        default='checkpoints/best_model.pt',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--sampling',
        type=str,
        default='balanced',
        choices=['greedy', 'balanced', 'creative', 'conservative', 'diverse'],
        help='Sampling strategy (balanced recommended)'
    )
    parser.add_argument(
        '--beam-width',
        type=int,
        default=1,
        help='Beam width for generation (1=no beam search, 5=beam search)'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='chat',
        choices=['chat', 'samples'],
        help='Mode: interactive chat or sample conversations'
    )
    args = parser.parse_args()
    
    # Check if checkpoint exists
    if not Path(args.model).exists():
        print(f"❌ Checkpoint not found: {args.model}")
        print("\nAvailable checkpoints:")
        checkpoints_dir = Path('checkpoints')
        if checkpoints_dir.exists():
            for ckpt in sorted(checkpoints_dir.glob('*.pt')):
                print(f"   - {ckpt}")
        else:
            print("   (none)")
        print("\nTrain a model first: python -m scripts.train_advanced")
        return
    
    # Load model
    print("🔧 Loading model...")
    device = get_device()
    model, vocab, config = load_model(args.model, device)
    print(f"✅ Model loaded from {args.model}")
    
    # Load checkpoint info
    checkpoint = torch.load(args.model, map_location='cpu')
    if 'epoch' in checkpoint:
        print(f"   Epoch: {checkpoint['epoch']}")
    if 'val_loss' in checkpoint:
        print(f"   Val Loss: {checkpoint['val_loss']:.4f}")
    if 'val_perplexity' in checkpoint:
        print(f"   Val Perplexity: {checkpoint['val_perplexity']:.2f}")
    
    # Run mode
    if args.mode == 'chat':
        interactive_chat(
            model, vocab, device,
            sampling_method=args.sampling,
            beam_width=args.beam_width
        )
    else:
        sample_chat(
            model, vocab, device,
            sampling_method=args.sampling,
            beam_width=args.beam_width
        )


if __name__ == '__main__':
    main()
