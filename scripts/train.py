"""
Training script for Seq2Seq chatbot
Streamlined implementation for quick training
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import time
from tqdm import tqdm
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.data.dataset import create_dataloaders
from src.utils.device import get_device
from src.utils.reproducibility import set_seed
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config


def train_epoch(model, train_loader, criterion, optimizer, device, grad_clip, teacher_forcing_ratio):
    """
    Train for one epoch.
    
    Args:
        model: Seq2Seq model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to use
        grad_clip: Gradient clipping value
        teacher_forcing_ratio: Teacher forcing probability
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    epoch_loss = 0
    
    with tqdm(train_loader, desc="Training", unit="batch") as pbar:
        for batch_idx, (src, src_lengths, trg, trg_lengths) in enumerate(pbar):
            # Move to device
            src = src.to(device)
            src_lengths = src_lengths.to(device)
            trg = trg.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio)
            
            # Reshape for loss calculation
            # outputs: [batch_size, trg_len, vocab_size]
            # trg: [batch_size, trg_len]
            
            # We want to predict trg[:, 1:] given trg[:, :-1]
            # outputs[:, 1:] contains predictions for trg[:, 1:]
            output_dim = outputs.shape[-1]
            
            # Flatten
            outputs = outputs[:, 1:].reshape(-1, output_dim)  # [(batch_size * (trg_len-1)), vocab_size]
            trg = trg[:, 1:].reshape(-1)  # [(batch_size * (trg_len-1))]
            
            # Calculate loss (ignore padding)
            loss = criterion(outputs, trg)
            
            # Backward pass
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            # Update weights
            optimizer.step()
            
            # Track loss
            epoch_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return epoch_loss / len(train_loader)


def evaluate(model, val_loader, criterion, device):
    """
    Evaluate model on validation set.
    
    Args:
        model: Seq2Seq model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to use
        
    Returns:
        Average validation loss
    """
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        with tqdm(val_loader, desc="Validation", unit="batch") as pbar:
            for src, src_lengths, trg, trg_lengths in pbar:
                # Move to device
                src = src.to(device)
                src_lengths = src_lengths.to(device)
                trg = trg.to(device)
                
                # Forward pass (no teacher forcing in validation)
                outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio=0.0)
                
                # Reshape for loss
                output_dim = outputs.shape[-1]
                outputs = outputs[:, 1:].reshape(-1, output_dim)
                trg = trg[:, 1:].reshape(-1)
                
                # Calculate loss
                loss = criterion(outputs, trg)
                epoch_loss += loss.item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return epoch_loss / len(val_loader)


def generate_sample_responses(model, val_loader, vocab, device, num_samples=3):
    """
    Generate sample responses to show model progress.
    
    Args:
        model: Seq2Seq model
        val_loader: Validation data loader
        vocab: Vocabulary
        device: Device
        num_samples: Number of samples to generate
    """
    model.eval()
    
    # Get a batch
    src, src_lengths, trg, _ = next(iter(val_loader))
    src = src.to(device)
    src_lengths = src_lengths.to(device)
    
    print("\n" + "="*60)
    print("SAMPLE GENERATIONS")
    print("="*60)
    
    with torch.no_grad():
        # Generate predictions
        predictions = model.generate(src[:num_samples], src_lengths[:num_samples], max_length=20)
    
    for i in range(num_samples):
        # Decode input
        input_tokens = src[i].cpu().tolist()
        input_text = ' '.join(vocab.decode(input_tokens, remove_special=True))
        
        # Decode target
        target_tokens = trg[i].cpu().tolist()
        target_text = ' '.join(vocab.decode(target_tokens, remove_special=True))
        
        # Decode prediction
        pred_tokens = predictions[i].cpu().tolist()
        pred_text = ' '.join(vocab.decode(pred_tokens, remove_special=True))
        
        print(f"\nSample {i+1}:")
        print(f"  Input:  {input_text[:80]}")
        print(f"  Target: {target_text[:80]}")
        print(f"  Pred:   {pred_text[:80]}")


def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, checkpoint_dir):
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        train_loss: Training loss
        val_loss: Validation loss
        checkpoint_dir: Directory to save checkpoint
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
    }
    
    checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
    torch.save(checkpoint, checkpoint_path)
    
    # Also save as latest
    latest_path = checkpoint_dir / 'checkpoint_latest.pt'
    torch.save(checkpoint, latest_path)
    
    print(f"✅ Checkpoint saved: {checkpoint_path}")


def train(config, num_epochs=None):
    """
    Main training function.
    
    Args:
        config: Configuration object
        num_epochs: Number of epochs (overrides config if provided)
    """
    print("="*60)
    print("SEQ2SEQ CHATBOT TRAINING")
    print("="*60)
    
    # Set seed for reproducibility
    set_seed(config.project.seed)
    print(f"✅ Seed set: {config.project.seed}")
    
    # Load vocabulary
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    print(f"✅ Vocabulary loaded: {len(vocab)} words")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(config, vocab)
    print(f"✅ DataLoaders created:")
    print(f"   - Train: {len(train_loader)} batches")
    print(f"   - Val: {len(val_loader)} batches")
    print(f"   - Test: {len(test_loader)} batches")
    
    # Get device
    force_device = config.device.force if hasattr(config, 'device') else None
    device = get_device(force_device)
    print(f"✅ Device: {device}")
    
    # Create model
    print("\nCreating model...")
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model created:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Model size: {total_params * 4 / 1024 / 1024:.2f} MB")
    
    # Loss function (ignore padding)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    print(f"✅ Loss function: CrossEntropyLoss (ignore_index={vocab.pad_idx})")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=config.training.learning_rate)
    print(f"✅ Optimizer: Adam (lr={config.training.learning_rate})")
    
    # Training parameters
#    num_epochs = num_epochs or config.training.num_epochs
    num_epochs = config.training.num_epochs
    grad_clip = config.training.gradient_clip
    teacher_forcing_ratio = config.training.teacher_forcing_ratio
    
    print(f"\n{'='*60}")
    print("TRAINING CONFIGURATION")
    print(f"{'='*60}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Learning rate: {config.training.learning_rate}")
    print(f"Gradient clip: {grad_clip}")
    print(f"Teacher forcing ratio: {teacher_forcing_ratio}")
    print(f"{'='*60}\n")
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 60)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip, teacher_forcing_ratio
        )
        
        # Validate
        val_loss = evaluate(model, val_loader, criterion, device)
        
        # Calculate perplexity
        train_ppl = torch.exp(torch.tensor(train_loss)).item()
        val_ppl = torch.exp(torch.tensor(val_loss)).item()
        
        epoch_time = time.time() - start_time
        
        # Print epoch summary
        print(f"\n{'='*60}")
        print(f"Epoch {epoch} Summary")
        print(f"{'='*60}")
        print(f"Train Loss: {train_loss:.4f} | Train PPL: {train_ppl:.2f}")
        print(f"Val Loss:   {val_loss:.4f} | Val PPL:   {val_ppl:.2f}")
        print(f"Time: {epoch_time:.2f}s")
        
        # Generate sample responses
        if epoch % 1 == 0:  # Every epoch
            generate_sample_responses(model, val_loader, vocab, device)
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, epoch, train_loss, val_loss,
            checkpoint_dir='checkpoints'
        )
        
        # Track best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"✅ New best validation loss: {val_loss:.4f}")
            # Save best model
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }
            torch.save(best_checkpoint, 'checkpoints/best_model.pt')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation perplexity: {torch.exp(torch.tensor(best_val_loss)).item():.2f}")
    print(f"Checkpoints saved in: checkpoints/")
    print("="*60)


if __name__ == "__main__":
    # Load config
    config = load_config('config.yaml')
    
    # Train for 3 epochs (quick test)
    # Change to config.training.num_epochs for full training
    train(config, num_epochs=3)
