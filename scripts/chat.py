"""
CLI Chat with Temperature Sampling
Better than greedy decoding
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


def generate_with_sampling(model, src, src_lengths, vocab, max_length=20, temperature=0.8):
    """Generate with temperature sampling"""
    batch_size = src.size(0)
    encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
    decoder_input = torch.tensor([vocab.sos_idx] * batch_size, device=src.device)
    
    predictions = []
    for _ in range(max_length):
        output, hidden, cell, _ = model.decoder(
            decoder_input, hidden, cell, encoder_outputs
        )
        
        logits = output / temperature
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
        
        predictions.append(next_token.unsqueeze(1))
        decoder_input = next_token
        
        if (next_token == vocab.eos_idx).all():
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
    
    print("\n" + "="*60)
    print("CHATBOT CLI - Sampling Mode (PPL: {:.2f})".format(checkpoint['val_perplexity']))
    print("="*60)
    print("Using temperature=0.8 for balanced responses")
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
                predictions = generate_with_sampling(model, src, src_lengths, vocab, 
                                                    max_length=20, temperature=0.8)
            
            response_ids = predictions[0].cpu().tolist()
            response_tokens = vocab.decode(response_ids, remove_special=True)
            response = ' '.join(response_tokens)
            
            print(f"Bot: {response}")
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == '__main__':
    main()
