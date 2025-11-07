"""
Evaluation and inference script for Seq2Seq chatbot
"""
import torch
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.utils.device import get_device
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config


def load_model(checkpoint_path, config, vocab, device):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        config: Configuration object
        vocab: Vocabulary
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    # Create model
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded from: {checkpoint_path}")
    if 'epoch' in checkpoint:
        print(f"   Epoch: {checkpoint['epoch']}")
    if 'val_loss' in checkpoint:
        print(f"   Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model


def chat_with_model(model, vocab, device, max_length=20):
    """
    Interactive chat with the model.
    
    Args:
        model: Trained model
        vocab: Vocabulary
        device: Device
        max_length: Maximum generation length
    """
    print("\n" + "="*60)
    print("CHATBOT INTERACTIVE MODE")
    print("="*60)
    print("Type 'quit' or 'exit' to end the conversation")
    print("Type 'help' for tips")
    print("="*60 + "\n")
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break
        
        if user_input.lower() == 'help':
            print("\nTips:")
            print("  - Keep sentences short (3-20 words)")
            print("  - Use simple, conversational language")
            print("  - The model was trained on movie dialogues")
            print()
            continue
        
        # Tokenize input
        tokens = user_input.lower().split()
        
        # Check length
        ####
        #if len(tokens) < 3 or len(tokens) > 20:
        #    print("Bot: [Please use 3-20 words]\n")
        #    continue
        
        if len(tokens) < 1 or len(tokens) > 20:
            print("Bot: [Please use 1-20 words]\n")
            continue
        # Encode
        token_ids = vocab.encode(tokens, add_sos=False, add_eos=False)
        
        # Create tensor
        src = torch.tensor([token_ids], dtype=torch.long).to(device)
        src_lengths = torch.tensor([len(token_ids)]).to(device)
        
        # Generate response
        with torch.no_grad():
            predictions = model.generate(src, src_lengths, max_length=max_length)
        
        # Decode response
        response_ids = predictions[0].cpu().tolist()
        response_tokens = vocab.decode(response_ids, remove_special=True)
        response = ' '.join(response_tokens)
        
        print(f"Bot: {response}\n")


def evaluate_samples(model, vocab, device, samples=None, max_length=20):
    """
    Evaluate model on sample inputs.
    
    Args:
        model: Trained model
        vocab: Vocabulary
        device: Device
        samples: List of sample inputs (uses defaults if None)
        max_length: Maximum generation length
    """
    if samples is None:
        samples = [
            "hello how are you",
            "what is your name",
            "where are you from",
            "do you like movies",
            "what do you want to do",
        ]
    
    print("\n" + "="*60)
    print("SAMPLE EVALUATIONS")
    print("="*60)
    
    for sample in samples:
        # Tokenize
        tokens = sample.lower().split()
        token_ids = vocab.encode(tokens, add_sos=False, add_eos=False)
        
        # Create tensor
        src = torch.tensor([token_ids], dtype=torch.long).to(device)
        src_lengths = torch.tensor([len(token_ids)]).to(device)
        
        # Generate
        with torch.no_grad():
            predictions = model.generate(src, src_lengths, max_length=max_length)
        
        # Decode
        response_ids = predictions[0].cpu().tolist()
        response_tokens = vocab.decode(response_ids, remove_special=True)
        response = ' '.join(response_tokens)
        
        print(f"\nInput:  {sample}")
        print(f"Output: {response}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Seq2Seq chatbot')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--mode', type=str, default='chat', choices=['chat', 'samples'],
                        help='Evaluation mode: chat (interactive) or samples (test inputs)')
    parser.add_argument('--max_length', type=int, default=20,
                        help='Maximum generation length')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config('config.yaml')
    
    # Load vocabulary
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    print(f"✅ Vocabulary loaded: {len(vocab)} words")
    
    # Get device
    force_device = config.device.force if hasattr(config, 'device') else None
    device = get_device(force_device)
    print(f"✅ Device: {device}")
    
    # Check if checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("   Please train the model first using: python scripts/train.py")
        sys.exit(1)
    
    # Load model
    model = load_model(checkpoint_path, config, vocab, device)
    
    # Run evaluation
    if args.mode == 'chat':
        chat_with_model(model, vocab, device, args.max_length)
    else:
        evaluate_samples(model, vocab, device, max_length=args.max_length)
