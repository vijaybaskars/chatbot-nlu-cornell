"""
Improved Training Script with Advanced Techniques
- Learning rate scheduling
- Adaptive teacher forcing
- Better early stopping
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import time
from tqdm import tqdm
import sys
import logging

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

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_epoch(model, train_loader, criterion, optimizer, device, grad_clip, teacher_forcing_ratio):
    """Train for one epoch with improved techniques"""
    model.train()
    epoch_loss = 0
    
    with tqdm(train_loader, desc="Training", unit="batch") as pbar:
        for batch_idx, (src, src_lengths, trg, trg_lengths) in enumerate(pbar):
            src = src.to(device)
            src_lengths = src_lengths.to(device)
            trg = trg.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio)
            
            # Calculate loss (skip SOS token)
            output_dim = outputs.shape[-1]
            outputs = outputs[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = criterion(outputs, trg)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return epoch_loss / len(train_loader)


def evaluate(model, val_loader, criterion, device):
    """Evaluate on validation set"""
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        with tqdm(val_loader, desc="Validation", unit="batch") as pbar:
            for src, src_lengths, trg, trg_lengths in pbar:
                src = src.to(device)
                src_lengths = src_lengths.to(device)
                trg = trg.to(device)
                
                # Forward pass (no teacher forcing)
                outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio=0.0)
                
                output_dim = outputs.shape[-1]
                outputs = outputs[:, 1:].reshape(-1, output_dim)
                trg = trg[:, 1:].reshape(-1)
                
                loss = criterion(outputs, trg)
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return epoch_loss / len(val_loader)


def generate_samples(model, val_loader, vocab, device, num_samples=5):
    """Generate sample responses"""
    model.eval()
    
    src, src_lengths, trg, _ = next(iter(val_loader))
    src = src.to(device)
    src_lengths = src_lengths.to(device)
    
    logger.info("\n" + "="*60)
    logger.info("SAMPLE GENERATIONS")
    logger.info("="*60)
    
    with torch.no_grad():
        predictions = model.generate(src[:num_samples], src_lengths[:num_samples], max_length=20)
    
    for i in range(num_samples):
        input_tokens = src[i].cpu().tolist()
        input_text = ' '.join(vocab.decode(input_tokens, remove_special=True))
        
        target_tokens = trg[i].cpu().tolist()
        target_text = ' '.join(vocab.decode(target_tokens, remove_special=True))
        
        pred_tokens = predictions[i].cpu().tolist()
        pred_text = ' '.join(vocab.decode(pred_tokens, remove_special=True))
        
        logger.info(f"\nSample {i+1}:")
        logger.info(f"  Input:  {input_text}")
        logger.info(f"  Target: {target_text}")
        logger.info(f"  Pred:   {pred_text}")


def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, val_ppl, checkpoint_dir):
    """Save checkpoint"""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_perplexity': val_ppl,
    }
    
    checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
    torch.save(checkpoint, checkpoint_path)


def train_improved(config):
    """
    Improved training with:
    - Learning rate scheduling
    - Adaptive teacher forcing
    - Better early stopping
    """
    logger.info("="*60)
    logger.info("IMPROVED SEQ2SEQ TRAINING")
    logger.info("="*60)
    
    # Setup
    set_seed(config.project.seed)
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    train_loader, val_loader, test_loader = create_dataloaders(config, vocab)
    device = get_device()
    
    logger.info(f"Device: {device}")
    logger.info(f"Vocabulary: {len(vocab)} words")
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    
    # Create model
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=config.training.learning_rate)
    
    # ✨ IMPROVEMENT 1: Learning Rate Scheduler
    # Reduces LR when validation loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min',
        factor=0.5,        # Reduce LR by 50%
        patience=2,        # Wait 2 epochs before reducing
        min_lr=1e-6
    )
    
    # Training config
    num_epochs = config.training.num_epochs
    grad_clip = config.training.gradient_clip
    initial_tf_ratio = config.training.teacher_forcing_ratio
    
    # ✨ IMPROVEMENT 2: Adaptive Teacher Forcing
    # Gradually reduce teacher forcing as model improves
    tf_decay = 0.95  # Decay factor per epoch
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING CONFIGURATION")
    logger.info("="*60)
    logger.info(f"Epochs: {num_epochs}")
    logger.info(f"Initial LR: {config.training.learning_rate}")
    logger.info(f"LR Scheduler: ReduceLROnPlateau (factor=0.5, patience=2)")
    logger.info(f"Initial Teacher Forcing: {initial_tf_ratio}")
    logger.info(f"TF Decay: {tf_decay} per epoch")
    logger.info(f"Gradient Clip: {grad_clip}")
    logger.info("="*60 + "\n")
    
    # Training loop
    best_val_loss = float('inf')
    patience = 7
    patience_counter = 0
    teacher_forcing_ratio = initial_tf_ratio
    prev_lr = optimizer.param_groups[0]['lr']
    
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        logger.info(f"\nEpoch {epoch}/{num_epochs}")
        logger.info(f"Teacher Forcing Ratio: {teacher_forcing_ratio:.3f}")
        logger.info(f"Learning Rate: {current_lr:.6f}")
        
        # Check if LR was reduced
        if current_lr < prev_lr:
            logger.info(f"   🔽 LR reduced from {prev_lr:.6f} to {current_lr:.6f}")
        prev_lr = current_lr
        
        logger.info("-" * 60)
        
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
        
        # Log results
        logger.info("\n" + "="*60)
        logger.info(f"Epoch {epoch} Results")
        logger.info("="*60)
        logger.info(f"Train Loss: {train_loss:.4f} | Train PPL: {train_ppl:.2f}")
        logger.info(f"Val Loss:   {val_loss:.4f} | Val PPL:   {val_ppl:.2f}")
        logger.info(f"Time: {epoch_time:.1f}s")
        
        # ✨ IMPROVEMENT 3: Step LR scheduler based on validation loss
        scheduler.step(val_loss)
        
        # ✨ IMPROVEMENT 4: Decay teacher forcing
        teacher_forcing_ratio = max(0.0, teacher_forcing_ratio * tf_decay)
        
        # Generate samples
        if epoch % 2 == 0 or epoch == 1:
            generate_samples(model, val_loader, vocab, device)
        
        # Save checkpoint
        save_checkpoint(model, optimizer, epoch, train_loss, val_loss, val_ppl, 'checkpoints')
        
        # Track best model
        if val_loss < best_val_loss:
            improvement = best_val_loss - val_loss
            best_val_loss = val_loss
            logger.info(f"   ✅ New best model! (improved by {improvement:.4f})")
            
            # Save best model
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_perplexity': val_ppl,
            }
            torch.save(best_checkpoint, 'checkpoints/best_model.pt')
            patience_counter = 0
        else:
            patience_counter += 1
            logger.info(f"   No improvement ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            logger.info(f"\n⚠️  Early stopping triggered at epoch {epoch}")
            break
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Best validation perplexity: {torch.exp(torch.tensor(best_val_loss)).item():.2f}")
    logger.info(f"Checkpoints saved in: checkpoints/")
    logger.info("="*60)


if __name__ == "__main__":
    config = load_config('config.yaml')
    train_improved(config)
