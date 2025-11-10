"""
CLI Chat with Temperature Sampling

Optimized with quality improvements:
- Longer responses (max_length=20)
- Minimum length enforcement (min_length=5)
- Quality filtering for broken responses
"""
import torch
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config
from src.utils.device import get_device
from src.inference.quality_filter import create_quality_filter


def generate_with_sampling(model, src, src_lengths, vocab, max_length=20, temperature=0.7, min_length=3, repetition_penalty=1.2, repetition_window=10):
    """
    Generate with temperature sampling, minimum length, and repetition penalty.

    Args:
        model: Seq2Seq model
        src: Source tensor
        src_lengths: Source lengths
        vocab: Vocabulary object
        max_length: Maximum generation length (default: 20)
        temperature: Sampling temperature (default: 0.7)
        min_length: Minimum generation length before allowing EOS (default: 3)
        repetition_penalty: Penalty for repeating tokens (default: 1.2, higher=more penalty)
        repetition_window: Window size for tracking repetitions (default: 10)
    """
    batch_size = src.size(0)
    encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
    decoder_input = torch.tensor([vocab.sos_idx] * batch_size, device=src.device)

    predictions = []
    for step in range(max_length):
        output, hidden, cell, _ = model.decoder(
            decoder_input, hidden, cell, encoder_outputs
        )

        logits = output / temperature

        # Enforce minimum length by masking EOS token
        if step < min_length:
            logits[:, vocab.eos_idx] = -float('inf')  # Prevent EOS before min_length

        # Apply repetition penalty
        if len(predictions) > 0 and repetition_penalty != 1.0:
            # Get tokens from recent history (within window)
            start_idx = max(0, len(predictions) - repetition_window)
            recent_tokens = [p[0].item() for p in predictions[start_idx:]]

            # Apply penalty to repeated tokens
            for token_id in set(recent_tokens):  # Use set to avoid duplicate penalties
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).squeeze(1)

        predictions.append(next_token.unsqueeze(1))
        decoder_input = next_token

        # Allow early stopping only after min_length
        if step >= min_length and (next_token == vocab.eos_idx).all():
            break

    return torch.cat(predictions, dim=1) if predictions else torch.tensor([[vocab.eos_idx]], device=src.device)


def main():
    print("Loading model...")
    config = load_config('config.yaml')
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    device = get_device()

    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)

    checkpoint = torch.load('checkpoints/best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Initialize quality filter
    quality_filter = create_quality_filter(
        min_content_words=2,
        allow_single_word=True,
        filter_incomplete=True,
        verbose=False  # Set to True to see filtering decisions
    )

    print("\n" + "="*60)
    print("CHATBOT CLI (PPL: {:.2f})".format(checkpoint['val_perplexity']))
    print("="*60)
    print("Using optimized sampling (T=0.7, min_length=3, max_length=20)")
    print("Type 'quit' to exit")
    print("="*60)
    print()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            tokens = user_input.lower().split()
            indices = vocab.encode(tokens, add_sos=True, add_eos=True)
            src = torch.tensor([indices]).to(device)
            src_lengths = torch.tensor([len(indices)]).to(device)

            with torch.no_grad():
                predictions = generate_with_sampling(
                    model, src, src_lengths, vocab,
                    max_length=20,
                    temperature=0.7,         # Balanced temperature
                    min_length=3,            # Allow shorter responses
                    repetition_penalty=1.2,  # Penalize repeated tokens
                    repetition_window=10     # Look back 10 tokens
                )

            response_ids = predictions[0].cpu().tolist()
            response_tokens = vocab.decode(response_ids, remove_special=True)

            # Apply quality filter
            filtered_tokens, was_filtered = quality_filter.process_response(
                response_tokens, use_fallback=True
            )
            response = ' '.join(filtered_tokens)

            print(f"Bot: {response}")
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == '__main__':
    main()
