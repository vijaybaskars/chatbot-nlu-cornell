"""
Simple Web Demo for Chatbot
WITH TEMPERATURE SAMPLING (Balanced)
"""

from flask import Flask, render_template, request, jsonify
import torch
import torch.nn.functional as F
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config
from src.utils.device import get_device

app = Flask(__name__)

# Global model variables
model = None
vocab = None
device = None
config = None

def load_model():
    """Load the trained model"""
    global model, vocab, device, config
    
    print("Loading model...")
    
    # Load config and vocab
    config = load_config('../config.yaml')
    vocab = Vocabulary.load('../data/processed/vocab.pkl')
    device = get_device()
    
    # Create model
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    
    # Load weights
    checkpoint = torch.load('../checkpoints/best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded (Perplexity: {checkpoint.get('val_perplexity', 'N/A')})")
    print("🎲 Using temperature sampling (temp=0.8) for better responses")

def generate_with_sampling(src, src_lengths, max_length=20, temperature=0.8):
    """
    Generate response using temperature sampling
    
    Args:
        src: Input tensor
        src_lengths: Input lengths
        max_length: Maximum generation length
        temperature: Sampling temperature (0.8 = balanced)
    
    Returns:
        Generated token predictions
    """
    batch_size = src.size(0)
    
    # Encode
    encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
    
    # Start with SOS token
    decoder_input = torch.tensor([vocab.sos_idx] * batch_size, device=src.device)
    
    predictions = []
    
    for _ in range(max_length):
        # Decode one step
        output, hidden, cell, _ = model.decoder(
            decoder_input, hidden, cell, encoder_outputs
        )
        
        # Apply temperature and sample from distribution
        logits = output / temperature
        probs = F.softmax(logits, dim=-1)
        
        # Sample instead of argmax (greedy)
        next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
        
        predictions.append(next_token.unsqueeze(1))
        decoder_input = next_token
        
        # Stop if EOS generated
        if (next_token == vocab.eos_idx).all():
            break
    
    if predictions:
        predictions = torch.cat(predictions, dim=1)
    else:
        predictions = torch.tensor([[vocab.eos_idx]], device=src.device)
    
    return predictions

def generate_response(input_text):
    """Generate response for input text using sampling"""
    try:
        # Tokenize
        tokens = input_text.lower().split()
        
        # Encode
        indices = vocab.encode(tokens, add_sos=True, add_eos=True)
        src = torch.tensor([indices]).to(device)
        src_lengths = torch.tensor([len(indices)]).to(device)
        
        # Generate with sampling (not greedy!)
        with torch.no_grad():
            predictions = generate_with_sampling(src, src_lengths, max_length=20, temperature=0.8)
        
        # Decode
        response_ids = predictions[0].cpu().tolist()
        response_tokens = vocab.decode(response_ids, remove_special=True)
        response = ' '.join(response_tokens)
        
        return response if response else "..."
        
    except Exception as e:
        print(f"Error: {e}")
        return "Sorry, I couldn't process that."

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Chat endpoint"""
    data = request.json
    user_message = data.get('message', '').strip()
    
    if not user_message:
        return jsonify({'response': 'Please type something!'})
    
    # Generate response
    bot_response = generate_response(user_message)
    
    return jsonify({'response': bot_response})

@app.route('/info')
def info():
    """Model info endpoint"""
    checkpoint = torch.load('../checkpoints/best_model.pt', map_location='cpu', weights_only=False)
    return jsonify({
        'model': 'Seq2Seq with Attention (Sampling Mode)',
        'parameters': sum(p.numel() for p in model.parameters()),
        'vocabulary_size': len(vocab),
        'val_perplexity': checkpoint.get('val_perplexity', 'N/A'),
        'epoch': checkpoint.get('epoch', 'N/A'),
        'sampling': 'Temperature 0.8'
    })

if __name__ == '__main__':
    load_model()
    print("\n" + "="*60)
    print("🚀 Starting Web Demo (SAMPLING MODE)")
    print("="*60)
    print("\n➡️  Open your browser and go to: http://localhost:5005\n")
    app.run(debug=False, host='0.0.0.0', port=5005)
