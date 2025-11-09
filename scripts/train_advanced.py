"""
Advanced training script with callbacks, metrics, and monitoring.

This script integrates all Phase 3 components:
- Callbacks (Step 4): Early stopping, LR scheduling, best model saving
- Metrics (Step 1): BLEU, perplexity, accuracy, diversity
- Evaluator (Step 2): Comprehensive evaluation
- Progress bars with tqdm
- Comprehensive logging
- Resume training support

Usage:
    python scripts/train_advanced.py
    python scripts/train_advanced.py --resume checkpoints/checkpoint_epoch_5.pt
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Dict, Optional
import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Project imports
from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.data.dataset import create_dataloaders
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config
from src.utils.device import get_device
from src.utils.reproducibility import set_seed

# Phase 3 imports
from src.training.callbacks import create_training_callbacks
from src.training.metrics import MetricsCalculator
from src.training.evaluator import Evaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def train_epoch(
    model: nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    config,
    epoch: int,
    vocab
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: Seq2Seq model
        train_loader: Training DataLoader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        config: Configuration object
        epoch: Current epoch number
        vocab: Vocabulary object
    
    Returns:
        Dictionary with training metrics
    """
    model.train()
    total_loss = 0
    total_tokens = 0
    
    # Progress bar
    pbar = tqdm(
        train_loader,
        desc=f'Epoch {epoch+1}/{config.training.num_epochs} [Train]',
        leave=False
    )
    
    for batch_idx, (src, src_lengths, trg, trg_lengths) in enumerate(pbar):
        # Move to device
        src = src.to(device)
        src_lengths = src_lengths.to(device)
        trg = trg.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs, _ = model(
            src,
            src_lengths,
            trg,
            teacher_forcing_ratio=config.training.teacher_forcing_ratio
        )
        
        # Calculate loss (skip SOS token, ignore padding)
        output_dim = outputs.shape[-1]
        outputs = outputs[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)
        
        loss = criterion(outputs, trg)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.training.gradient_clip
        )
        
        # Update weights
        optimizer.step()
        
        # Track loss
        batch_loss = loss.item()
        batch_tokens = (trg != vocab.pad_idx).sum().item()
        total_loss += batch_loss * batch_tokens
        total_tokens += batch_tokens
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{batch_loss:.4f}',
            'ppl': f'{MetricsCalculator.calculate_perplexity(batch_loss):.2f}'
        })
    
    # Calculate epoch metrics
    avg_loss = total_loss / total_tokens
    perplexity = MetricsCalculator.calculate_perplexity(avg_loss)
    
    return {
        'train_loss': avg_loss,
        'train_perplexity': perplexity
    }


def validate_epoch(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    vocab,
    epoch: int,
    config
) -> Dict[str, float]:
    """
    Validate for one epoch.
    
    Args:
        model: Seq2Seq model
        val_loader: Validation DataLoader
        criterion: Loss function
        device: Device to validate on
        vocab: Vocabulary object
        epoch: Current epoch number
        config: Configuration object
    
    Returns:
        Dictionary with validation metrics
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    # Progress bar
    pbar = tqdm(
        val_loader,
        desc=f'Epoch {epoch+1}/{config.training.num_epochs} [Val]',
        leave=False
    )
    
    with torch.no_grad():
        for src, src_lengths, trg, trg_lengths in pbar:
            # Move to device
            src = src.to(device)
            src_lengths = src_lengths.to(device)
            trg = trg.to(device)
            
            # Forward pass (no teacher forcing in validation)
            outputs, _ = model(src, src_lengths, trg, teacher_forcing_ratio=0.0)
            
            # Calculate loss
            output_dim = outputs.shape[-1]
            outputs = outputs[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = criterion(outputs, trg)
            
            # Track loss
            batch_loss = loss.item()
            batch_tokens = (trg != vocab.pad_idx).sum().item()
            total_loss += batch_loss * batch_tokens
            total_tokens += batch_tokens
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{batch_loss:.4f}',
                'ppl': f'{MetricsCalculator.calculate_perplexity(batch_loss):.2f}'
            })
    
    # Calculate epoch metrics
    avg_loss = total_loss / total_tokens
    perplexity = MetricsCalculator.calculate_perplexity(avg_loss)
    
    return {
        'val_loss': avg_loss,
        'val_perplexity': perplexity
    }


def comprehensive_evaluation(
    model: nn.Module,
    test_loader,
    device: torch.device,
    vocab,
    max_batches: int = 50
) -> Dict[str, float]:
    """
    Run comprehensive evaluation with all metrics.
    
    Args:
        model: Seq2Seq model
        test_loader: Test DataLoader
        device: Device
        vocab: Vocabulary
        max_batches: Maximum batches to evaluate
    
    Returns:
        Dictionary with all metrics
    """
    logger.info("Running comprehensive evaluation...")
    
    # Use evaluator from Step 2
    evaluator = Evaluator(model, vocab, device)
    results = evaluator.evaluate(test_loader, max_batches=max_batches)
    
    # Log results
    logger.info("\n" + "="*60)
    logger.info("EVALUATION RESULTS")
    logger.info("="*60)
    logger.info(f"Loss: {results['loss']:.4f}")
    logger.info(f"Perplexity: {results['perplexity']:.2f}")
    logger.info(f"BLEU-1: {results['bleu']['bleu-1']:.4f}")
    logger.info(f"BLEU-2: {results['bleu']['bleu-2']:.4f}")
    logger.info(f"BLEU-4: {results['bleu']['bleu']:.4f}")
    logger.info(f"Token Accuracy: {results['accuracy']['token']:.4f}")
    logger.info(f"Sequence Accuracy: {results['accuracy']['sequence']:.4f}")
    logger.info(f"Distinct-1: {results['diversity']['distinct-1']:.4f}")
    logger.info(f"Distinct-2: {results['diversity']['distinct-2']:.4f}")
    logger.info("="*60)
    
    return results


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    config,
    callbacks,
    filepath: Path
):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer to save
        epoch: Current epoch
        metrics: Training metrics
        config: Configuration
        callbacks: Callbacks (for state)
        filepath: Path to save checkpoint
    """
    early_stop, lr_scheduler, best_saver, metric_tracker = callbacks
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'config': config,
        # Callback states
        'early_stop_state': early_stop.get_state(),
        'lr_scheduler_state': lr_scheduler.get_state(),
        'best_saver_state': best_saver.get_state(),
        'metric_tracker_state': metric_tracker.get_state()
    }
    
    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved: {filepath}")


def load_checkpoint(
    filepath: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    callbacks,
    device: torch.device
):
    """
    Load training checkpoint.
    
    Args:
        filepath: Path to checkpoint
        model: Model to load into
        optimizer: Optimizer to load into
        callbacks: Callbacks to restore state
        device: Device to map to
    
    Returns:
        Starting epoch number
    """
    logger.info(f"Loading checkpoint: {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Restore callback states
    early_stop, lr_scheduler, best_saver, metric_tracker = callbacks
    if 'early_stop_state' in checkpoint:
        early_stop.load_state(checkpoint['early_stop_state'])
    if 'lr_scheduler_state' in checkpoint:
        lr_scheduler.load_state(checkpoint['lr_scheduler_state'])
    if 'best_saver_state' in checkpoint:
        best_saver.load_state(checkpoint['best_saver_state'])
    if 'metric_tracker_state' in checkpoint:
        metric_tracker.load_state(checkpoint['metric_tracker_state'])
    
    start_epoch = checkpoint['epoch'] + 1
    logger.info(f"Resuming from epoch {start_epoch}")
    
    return start_epoch


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    config,
    vocab,
    resume_from: Optional[Path] = None
):
    """
    Main training loop with all Phase 3 features.
    
    Args:
        model: Seq2Seq model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        test_loader: Test DataLoader
        optimizer: Optimizer
        criterion: Loss function
        device: Device
        config: Configuration
        vocab: Vocabulary
        resume_from: Optional checkpoint to resume from
    """
    # Create callbacks (Step 4)
    logger.info("Creating training callbacks...")
    early_stop, lr_scheduler, best_saver, metric_tracker = create_training_callbacks(
        optimizer=optimizer,
        save_dir='checkpoints',
        early_stopping_patience=config.training.early_stopping.patience,
        lr_scheduler_patience=config.training.lr_scheduler.patience,
        mode='min'
    )
    
    callbacks = (early_stop, lr_scheduler, best_saver, metric_tracker)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if resume_from and Path(resume_from).exists():
        start_epoch = load_checkpoint(
            resume_from,
            model,
            optimizer,
            callbacks,
            device
        )
    
    # Training loop
    logger.info("\n" + "="*60)
    logger.info("STARTING TRAINING")
    logger.info("="*60)
    logger.info(f"Total epochs: {config.training.num_epochs}")
    logger.info(f"Starting from epoch: {start_epoch}")
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    logger.info(f"Device: {device}")
    logger.info("="*60 + "\n")
    
    for epoch in range(start_epoch, config.training.num_epochs):
        epoch_start_time = time.time()
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, criterion,
            device, config, epoch, vocab
        )
        
        # Validate
        val_metrics = validate_epoch(
            model, val_loader, criterion, device,
            vocab, epoch, config
        )
        
        # Combine metrics
        all_metrics = {**train_metrics, **val_metrics}
        
        # Update callbacks
        metric_tracker.update(all_metrics)
        lr_scheduler.step(val_metrics['val_loss'])
        best_saver.step(
            metric=val_metrics['val_loss'],
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            **all_metrics
        )
        
        # Log epoch summary
        epoch_time = time.time() - epoch_start_time
        current_lr = lr_scheduler.get_last_lr()
        
        logger.info(
            f"Epoch {epoch+1:3d}/{config.training.num_epochs} | "
            f"Train Loss: {train_metrics['train_loss']:.4f} | "
            f"Train PPL: {train_metrics['train_perplexity']:.2f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Val PPL: {val_metrics['val_perplexity']:.2f} | "
            f"LR: {current_lr:.6f} | "
            f"Wait: {early_stop.wait_count}/{early_stop.patience} | "
            f"Time: {epoch_time:.1f}s"
        )
        
        # Save periodic checkpoint
        if (epoch + 1) % config.training.checkpointing.save_every_n_epochs == 0:
            checkpoint_path = Path('checkpoints') / f'checkpoint_epoch_{epoch+1}.pt'
            save_checkpoint(
                model, optimizer, epoch, all_metrics,
                config, callbacks, checkpoint_path
            )
        
        # Check early stopping
        if early_stop.step(val_metrics['val_loss'], model):
            logger.info(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
            logger.info(f"Best validation loss: {early_stop.best_value:.4f}")
            break
    
    # Training complete
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    
    # Get best metrics
    best_val_loss, best_epoch = metric_tracker.get_best('val_loss', mode='min')
    logger.info(f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch+1}")
    logger.info(f"Best model saved: {best_saver.best_path}")
    
    # Comprehensive evaluation on test set
    logger.info("\nRunning final evaluation on test set...")
    
    # Load best model
    if best_saver.best_path and best_saver.best_path.exists():
        checkpoint = torch.load(best_saver.best_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Loaded best model for evaluation")
    
    test_results = comprehensive_evaluation(
        model, test_loader, device, vocab, max_batches=100
    )
    
    logger.info("="*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Advanced training script')
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    args = parser.parse_args()
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Set random seed
    set_seed(config.project.seed)
    logger.info(f"Random seed set to {config.project.seed}")
    
    # Get device
    device = get_device(config.device.force if hasattr(config.device, 'force') else None)
    logger.info(f"Using device: {device}")
    
    # Load vocabulary
    logger.info("Loading vocabulary...")
    vocab_path = Path(config.data.processed_path) / 'vocab.pkl'
    vocab = Vocabulary.load(str(vocab_path))
    logger.info(f"Vocabulary size: {len(vocab)} words")
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(config, vocab)
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    # Create model
    logger.info("Creating model...")
    encoder = create_encoder_from_config(config, vocab)
    attention = create_attention_from_config(config, 'bahdanau')
    decoder = create_decoder_from_config(config, vocab, attention)
    model = create_seq2seq_from_config(config, vocab, encoder, decoder)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")
    
    # Create optimizer and criterion
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
   # criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_idx,
        label_smoothing=0.1  # Prevents overconfidence
    )
    
    logger.info(f"Optimizer: {config.training.optimizer}")
    logger.info(f"Learning rate: {config.training.learning_rate}")
    
    # Train
    train(
        model, train_loader, val_loader, test_loader,
        optimizer, criterion, device, config, vocab,
        resume_from=args.resume
    )
    
    logger.info("\n✅ Training complete!")


if __name__ == '__main__':
    main()
