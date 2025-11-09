"""
Training Script with Knowledge Distillation

This is a simplified training script with knowledge distillation already integrated.
Just copy this to scripts/train_distillation.py and run!

Expected improvement: Perplexity 332 → 220-250
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from pathlib import Path
from tqdm import tqdm
import time

from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.data.dataset import create_dataloaders
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config
from src.utils.device import get_device
from src.utils.reproducibility import set_seed
from src.training.knowledge_distillation import create_distillation_trainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_epoch_with_distillation(
    model, train_loader, optimizer, criterion, device, config, vocab,
    distillation_trainer=None, epoch=0
):
    """Train one epoch with optional knowledge distillation"""
    
    model.train()
    running_loss = 0.0
    running_data_loss = 0.0
    running_distill_loss = 0.0
    
    # Progress bar
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, (src, src_lengths, trg, trg_lengths) in enumerate(pbar):
        src = src.to(device)
        src_lengths = src_lengths.to(device)
        trg = trg.to(device)
        
        # Forward pass
        outputs, _ = model(
            src, src_lengths, trg,
            teacher_forcing_ratio=config.training.teacher_forcing_ratio
        )
        
        # Compute loss based on whether distillation is enabled
        if distillation_trainer is not None:
            # KNOWLEDGE DISTILLATION
            
            # Decode input texts for teacher
            input_texts = []
            for i in range(src.size(0)):
                tokens = src[i].cpu().tolist()
                # Remove special tokens
                tokens = [t for t in tokens if t not in [vocab.pad_idx, vocab.sos_idx, vocab.eos_idx]]
                # Convert to words
                words = [vocab.idx2word.get(t, '<UNK>') for t in tokens if t < len(vocab)]
                text = ' '.join(words) if words else "hello"
                input_texts.append(text)
            
            # Compute combined loss
            try:
                total_loss, data_loss, distill_loss = distillation_trainer.compute_combined_loss(
                    student_logits=outputs[:, 1:],  # Skip SOS
                    targets=trg[:, 1:],
                    input_texts=input_texts,
                    criterion=criterion,
                    vocab=vocab
                )
                
                running_data_loss += data_loss.item()
                running_distill_loss += distill_loss.item()
                
            except Exception as e:
                logger.warning(f"Distillation failed for batch {batch_idx}: {e}")
                # Fall back to standard loss
                output_dim = outputs.shape[-1]
                outputs_flat = outputs[:, 1:].reshape(-1, output_dim)
                targets_flat = trg[:, 1:].reshape(-1)
                total_loss = criterion(outputs_flat, targets_flat)
                data_loss = total_loss
                distill_loss = torch.tensor(0.0)
        
        else:
            # STANDARD TRAINING (no distillation)
            output_dim = outputs.shape[-1]
            outputs_flat = outputs[:, 1:].reshape(-1, output_dim)
            targets_flat = trg[:, 1:].reshape(-1)
            total_loss = criterion(outputs_flat, targets_flat)
            data_loss = total_loss
            distill_loss = torch.tensor(0.0)
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.training.gradient_clip
        )
        optimizer.step()
        
        running_loss += total_loss.item()
        
        # Update progress bar
        if distillation_trainer is not None:
            pbar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'data': f'{data_loss.item():.4f}',
                'distill': f'{distill_loss.item():.4f}'
            })
        else:
            pbar.set_postfix({'loss': f'{total_loss.item():.4f}'})
    
    # Calculate average losses
    avg_loss = running_loss / len(train_loader)
    avg_data_loss = running_data_loss / len(train_loader) if distillation_trainer else 0
    avg_distill_loss = running_distill_loss / len(train_loader) if distillation_trainer else 0
    
    return avg_loss, avg_data_loss, avg_distill_loss


def validate(model, val_loader, criterion, device, vocab):
    """Validation loop"""
    
    model.eval()
    running_loss = 0.0
    
    with torch.no_grad():
        for src, src_lengths, trg, trg_lengths in val_loader:
            src = src.to(device)
            src_lengths = src_lengths.to(device)
            trg = trg.to(device)
            
            # Forward pass (no teacher forcing)
            outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio=0.0)
            
            # Compute loss
            output_dim = outputs.shape[-1]
            outputs_flat = outputs[:, 1:].reshape(-1, output_dim)
            targets_flat = trg[:, 1:].reshape(-1)
            
            loss = criterion(outputs_flat, targets_flat)
            running_loss += loss.item()
    
    avg_loss = running_loss / len(val_loader)
    return avg_loss


def main():
    """Main training function"""
    
    logger.info("="*60)
    logger.info("TRAINING WITH KNOWLEDGE DISTILLATION")
    logger.info("="*60)
    
    # Load config
    config = load_config('config.yaml')
    set_seed(config.project.seed)
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load vocabulary
    logger.info("Loading vocabulary...")
    vocab = Vocabulary.load('data/processed/vocab.pkl')
    logger.info(f"Vocabulary size: {len(vocab)}")
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(config, vocab)
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    
    # Create model
    logger.info("Creating model...")
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")
    
    # Initialize distillation trainer
    distillation_trainer = None
    if hasattr(config, 'distillation') and config.distillation.get('enabled', False):
        logger.info("\n" + "="*60)
        logger.info("INITIALIZING KNOWLEDGE DISTILLATION")
        logger.info("="*60)
        try:
            distillation_trainer = create_distillation_trainer(config, device)
            logger.info("✅ DialoGPT teacher model loaded successfully!")
            logger.info(f"   Temperature: {distillation_trainer.temperature}")
            logger.info(f"   Alpha (teacher weight): {distillation_trainer.alpha}")
            logger.info("="*60 + "\n")
        except Exception as e:
            logger.error(f"Failed to load teacher model: {e}")
            logger.info("Continuing with standard training (no distillation)")
            distillation_trainer = None
    else:
        logger.info("Distillation not enabled in config")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_idx,
        label_smoothing=getattr(config.training, 'label_smoothing', 0.1)
    )
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=getattr(config.training, 'weight_decay', 0.0001)
    )
    
    # Create checkpoint directory
    checkpoint_dir = Path('checkpoints')
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    patience = getattr(config.training, 'early_stopping_patience', 7)
    
    logger.info("\n" + "="*60)
    logger.info("STARTING TRAINING")
    logger.info("="*60)
    logger.info(f"Total epochs: {config.training.num_epochs}")
    logger.info(f"Distillation: {'ENABLED ✅' if distillation_trainer else 'Disabled'}")
    logger.info("="*60 + "\n")
    
    for epoch in range(1, config.training.num_epochs + 1):
        start_time = time.time()
        
        # Train
        train_loss, data_loss, distill_loss = train_epoch_with_distillation(
            model, train_loader, optimizer, criterion, device, config, vocab,
            distillation_trainer, epoch
        )
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device, vocab)
        
        # Calculate perplexity
        train_ppl = torch.exp(torch.tensor(train_loss)).item()
        val_ppl = torch.exp(torch.tensor(val_loss)).item()
        
        epoch_time = time.time() - start_time
        
        # Log results
        if distillation_trainer:
            logger.info(
                f"Epoch {epoch:2d}/{config.training.num_epochs} | "
                f"Train Loss: {train_loss:.4f} (Data: {data_loss:.4f}, Distill: {distill_loss:.4f}) | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | "
                f"Time: {epoch_time:.1f}s"
            )
        else:
            logger.info(
                f"Epoch {epoch:2d}/{config.training.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | "
                f"Time: {epoch_time:.1f}s"
            )
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_perplexity': val_ppl,
            'config': config
        }
        
        torch.save(checkpoint, checkpoint_dir / f'checkpoint_epoch_{epoch}.pt')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, checkpoint_dir / 'best_model.pt')
            logger.info(f"   ✅ New best model saved! (Val Loss: {val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            logger.info(f"   No improvement ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            logger.info(f"\n⚠️  Early stopping triggered at epoch {epoch}")
            break
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Best model saved: checkpoints/best_model.pt")
    logger.info("="*60)
    
    # Final message
    if distillation_trainer:
        logger.info("\n🎉 Knowledge distillation training complete!")
        logger.info("Expected improvement: 30-40% perplexity reduction")
        logger.info("\nTest your improved model:")
        logger.info("  python -m scripts.chat --sampling balanced --mode samples")
    

if __name__ == '__main__':
    main()
