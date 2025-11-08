"""
Comprehensive model evaluator for seq2seq chatbot.

This module provides batch-wise evaluation with automatic metric collection:
- Uses existing model.generate() and model.forward() methods
- Calculates BLEU, perplexity, accuracy, and diversity metrics
- Tracks progress during evaluation
- Aggregates results across batches

SAFETY: No model modifications - uses only existing interfaces from Phase 2.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import time

from src.training.metrics import MetricsCalculator


class Evaluator:
    """
    Comprehensive evaluator for seq2seq models.
    
    Features:
    - Batch-wise evaluation with progress tracking
    - Multiple metrics: BLEU, perplexity, accuracy, diversity
    - Works with existing Phase 2 model interfaces
    - No model modifications required
    
    Example:
        >>> evaluator = Evaluator(model, vocab, device)
        >>> results = evaluator.evaluate(test_loader, max_batches=100)
        >>> print(f"BLEU-4: {results['bleu']['bleu']:.4f}")
    """
    
    def __init__(
        self,
        model: nn.Module,
        vocab,
        device: torch.device,
        pad_idx: int = 0,
        sos_idx: int = 1,
        eos_idx: int = 2
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Seq2Seq model (from Phase 2)
            vocab: Vocabulary object (from Phase 2)
            device: Device to run evaluation on (MPS/CUDA/CPU)
            pad_idx: Padding token index (default: 0)
            sos_idx: Start of sequence token index (default: 1)
            eos_idx: End of sequence token index (default: 2)
        """
        self.model = model
        self.vocab = vocab
        self.device = device
        self.pad_idx = pad_idx
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        
        # Loss function for perplexity calculation
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    def evaluate(
        self,
        dataloader,
        max_batches: Optional[int] = None,
        compute_bleu: bool = True,
        compute_diversity: bool = True,
        verbose: bool = True
    ) -> Dict[str, any]:
        """
        Evaluate model on dataset.
        
        Args:
            dataloader: DataLoader with (src, src_len, trg, trg_len) batches
            max_batches: Maximum number of batches to evaluate (None = all)
            compute_bleu: Whether to compute BLEU scores (slower)
            compute_diversity: Whether to compute diversity metrics
            verbose: Whether to show progress bar
        
        Returns:
            Dictionary with evaluation results:
            {
                'loss': float,
                'perplexity': float,
                'accuracy': dict,
                'bleu': dict (if compute_bleu=True),
                'diversity': dict (if compute_diversity=True),
                'num_samples': int,
                'num_batches': int,
                'time_elapsed': float
            }
        
        Example:
            >>> results = evaluator.evaluate(val_loader, max_batches=50)
            >>> print(f"Loss: {results['loss']:.4f}")
            >>> print(f"BLEU-4: {results['bleu']['bleu']:.4f}")
        """
        self.model.eval()
        
        # Initialize metric collectors
        losses = []
        all_predictions = []
        all_targets = []
        
        # For BLEU calculation
        all_pred_tokens = []
        all_target_tokens = []
        
        # For diversity
        all_generated_tokens = []
        
        # Timing
        start_time = time.time()
        
        # Determine total batches
        total_batches = len(dataloader) if max_batches is None else min(max_batches, len(dataloader))
        
        # Progress bar
        iterator = tqdm(
            enumerate(dataloader),
            total=total_batches,
            desc="Evaluating",
            disable=not verbose
        )
        
        with torch.no_grad():
            for batch_idx, (src, src_lengths, trg, trg_lengths) in iterator:
                # Check if we've reached max_batches
                if max_batches and batch_idx >= max_batches:
                    break
                
                # Move to device
                src = src.to(self.device)
                src_lengths = src_lengths.to(self.device)
                trg = trg.to(self.device)
                
                # Forward pass for loss calculation
                # Uses existing model.forward() - NO MODEL CHANGES
                outputs, _ = self.model(
                    src, src_lengths, trg, 
                    teacher_forcing_ratio=0.0  # No teacher forcing in eval
                )
                
                # Calculate loss (ignore padding)
                # outputs: [batch_size, trg_len, vocab_size]
                # trg: [batch_size, trg_len]
                output_dim = outputs.shape[-1]
                outputs_flat = outputs[:, 1:].reshape(-1, output_dim)  # Skip SOS
                trg_flat = trg[:, 1:].reshape(-1)  # Skip SOS
                
                batch_loss = self.criterion(outputs_flat, trg_flat)
                losses.append(batch_loss.item())
                
                # Get predictions for accuracy
                predictions = outputs.argmax(dim=-1)  # [batch_size, trg_len]
                all_predictions.append(predictions.cpu())
                all_targets.append(trg.cpu())
                
                # Generate sequences for BLEU/diversity
                # Uses existing model.generate() - NO MODEL CHANGES
                if compute_bleu or compute_diversity:
                    generated = self.model.generate(
                        src, src_lengths, 
                        max_length=50  # Reasonable max length
                    )
                    
                    # Decode for BLEU
                    if compute_bleu:
                        for i in range(generated.shape[0]):
                            # Decode prediction
                            pred_ids = generated[i].cpu().tolist()
                            pred_tokens = self.vocab.decode(pred_ids, remove_special=True)
                            all_pred_tokens.append(pred_tokens)
                            
                            # Decode target
                            target_ids = trg[i].cpu().tolist()
                            target_tokens = self.vocab.decode(target_ids, remove_special=True)
                            all_target_tokens.append(target_tokens)
                    
                    # Collect for diversity
                    if compute_diversity:
                        for i in range(generated.shape[0]):
                            gen_ids = generated[i].cpu().tolist()
                            gen_tokens = self.vocab.decode(gen_ids, remove_special=True)
                            all_generated_tokens.append(gen_tokens)
                
                # Update progress bar
                if verbose:
                    iterator.set_postfix({
                        'loss': f"{batch_loss.item():.4f}",
                        'batch': f"{batch_idx+1}/{total_batches}"
                    })
        
        # Calculate aggregate metrics
        results = self._compute_metrics(
            losses=losses,
            predictions=all_predictions,
            targets=all_targets,
            pred_tokens=all_pred_tokens if compute_bleu else None,
            target_tokens=all_target_tokens if compute_bleu else None,
            generated_tokens=all_generated_tokens if compute_diversity else None
        )
        
        # Add metadata
        results['num_samples'] = sum(p.shape[0] for p in all_predictions)
        results['num_batches'] = len(losses)
        results['time_elapsed'] = time.time() - start_time
        
        return results
    
    def _compute_metrics(
        self,
        losses: List[float],
        predictions: List[torch.Tensor],
        targets: List[torch.Tensor],
        pred_tokens: Optional[List[List[str]]] = None,
        target_tokens: Optional[List[List[str]]] = None,
        generated_tokens: Optional[List[List[str]]] = None
    ) -> Dict[str, any]:
        """
        Compute all metrics from collected data.
        
        Args:
            losses: List of batch losses
            predictions: List of prediction tensors
            targets: List of target tensors
            pred_tokens: Optional list of decoded predictions
            target_tokens: Optional list of decoded targets
            generated_tokens: Optional list of generated sequences
        
        Returns:
            Dictionary with all computed metrics
        """
        results = {}
        
        # Loss and perplexity
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        results['loss'] = avg_loss
        results['perplexity'] = MetricsCalculator.calculate_perplexity(avg_loss)
        
        # Token accuracy (from teacher forcing predictions)
        all_preds = torch.cat(predictions, dim=0)
        all_targets = torch.cat(targets, dim=0)
        accuracy_metrics = MetricsCalculator.calculate_accuracy(
            all_preds, all_targets, pad_idx=self.pad_idx
        )
        results['accuracy'] = accuracy_metrics
        
        # BLEU scores
        if pred_tokens and target_tokens:
            bleu_scores = MetricsCalculator.calculate_bleu(
                target_tokens, pred_tokens
            )
            results['bleu'] = bleu_scores
        
        # Diversity metrics
        if generated_tokens:
            diversity_metrics = MetricsCalculator.calculate_diversity_metrics(
                generated_tokens
            )
            results['diversity'] = diversity_metrics
        
        return results
    
    def evaluate_samples(
        self,
        dataloader,
        num_samples: int = 5,
        max_length: int = 50
    ) -> List[Dict[str, any]]:
        """
        Evaluate and return individual samples for inspection.
        
        Args:
            dataloader: DataLoader with batches
            num_samples: Number of samples to evaluate
            max_length: Maximum generation length
        
        Returns:
            List of dictionaries, each containing:
            {
                'source': List[str],
                'target': List[str],
                'prediction': List[str],
                'source_ids': List[int],
                'target_ids': List[int],
                'prediction_ids': List[int]
            }
        
        Example:
            >>> samples = evaluator.evaluate_samples(test_loader, num_samples=3)
            >>> for i, sample in enumerate(samples):
            ...     print(f"Source: {' '.join(sample['source'])}")
            ...     print(f"Target: {' '.join(sample['target'])}")
            ...     print(f"Prediction: {' '.join(sample['prediction'])}")
        """
        self.model.eval()
        samples = []
        
        with torch.no_grad():
            for src, src_lengths, trg, trg_lengths in dataloader:
                if len(samples) >= num_samples:
                    break
                
                # Move to device
                src = src.to(self.device)
                src_lengths = src_lengths.to(self.device)
                
                # Generate predictions
                predictions = self.model.generate(src, src_lengths, max_length=max_length)
                
                # Process each sample in batch
                batch_size = min(src.shape[0], num_samples - len(samples))
                for i in range(batch_size):
                    # Get IDs
                    src_ids = src[i].cpu().tolist()
                    trg_ids = trg[i].cpu().tolist()
                    pred_ids = predictions[i].cpu().tolist()
                    
                    # Decode to tokens
                    src_tokens = self.vocab.decode(src_ids, remove_special=False)
                    trg_tokens = self.vocab.decode(trg_ids, remove_special=True)
                    pred_tokens = self.vocab.decode(pred_ids, remove_special=True)
                    
                    samples.append({
                        'source': src_tokens,
                        'target': trg_tokens,
                        'prediction': pred_tokens,
                        'source_ids': src_ids,
                        'target_ids': trg_ids,
                        'prediction_ids': pred_ids
                    })
                
                if len(samples) >= num_samples:
                    break
        
        return samples
    
    def print_evaluation_report(self, results: Dict[str, any]):
        """
        Print formatted evaluation report.
        
        Args:
            results: Results dictionary from evaluate()
        
        Example:
            >>> results = evaluator.evaluate(test_loader)
            >>> evaluator.print_evaluation_report(results)
        """
        print("\n" + "=" * 70)
        print("EVALUATION REPORT")
        print("=" * 70)
        
        # Basic metrics
        print(f"\n📊 Basic Metrics:")
        print(f"  Loss:       {results['loss']:.4f}")
        print(f"  Perplexity: {results['perplexity']:.2f}")
        
        # Accuracy
        if 'accuracy' in results:
            acc = results['accuracy']
            print(f"\n✅ Accuracy:")
            print(f"  Token:    {acc['token_accuracy']:.2%} ({acc['correct_tokens']}/{acc['total_tokens']})")
            print(f"  Sequence: {acc['sequence_accuracy']:.2%} ({acc['correct_sequences']}/{acc['total_sequences']})")
        
        # BLEU
        if 'bleu' in results:
            bleu = results['bleu']
            print(f"\n🎯 BLEU Scores:")
            print(f"  BLEU-1: {bleu['bleu-1']:.4f}")
            print(f"  BLEU-2: {bleu['bleu-2']:.4f}")
            print(f"  BLEU-3: {bleu['bleu-3']:.4f}")
            print(f"  BLEU-4: {bleu['bleu']:.4f}")
        
        # Diversity
        if 'diversity' in results:
            div = results['diversity']
            print(f"\n🌈 Diversity Metrics:")
            print(f"  Distinct-1:  {div['distinct-1']:.4f}")
            print(f"  Distinct-2:  {div['distinct-2']:.4f}")
            print(f"  Entropy:     {div['entropy']:.2f}")
            print(f"  Vocab Usage: {div['vocab_usage']} unique tokens")
            print(f"  Avg Length:  {div['avg_length']:.1f} tokens")
        
        # Metadata
        print(f"\n📈 Evaluation Stats:")
        print(f"  Samples:  {results['num_samples']}")
        print(f"  Batches:  {results['num_batches']}")
        print(f"  Time:     {results['time_elapsed']:.2f}s")
        
        print("=" * 70)


if __name__ == "__main__":
    """
    Self-test and example usage.
    
    Run: python -m src.training.evaluator
    """
    print("=" * 70)
    print("Evaluator Module - Self Test")
    print("=" * 70)
    
    # Note: This requires a trained model and data
    # For actual testing, run: pytest tests/test_evaluator.py
    
    print("\n✅ Module loaded successfully!")
    print("\nUsage Example:")
    print("""
    from src.training.evaluator import Evaluator
    
    # Create evaluator
    evaluator = Evaluator(model, vocab, device)
    
    # Evaluate on test set
    results = evaluator.evaluate(test_loader, max_batches=100)
    
    # Print report
    evaluator.print_evaluation_report(results)
    
    # Get sample predictions
    samples = evaluator.evaluate_samples(test_loader, num_samples=5)
    for sample in samples:
        print(f"Source: {' '.join(sample['source'])}")
        print(f"Target: {' '.join(sample['target'])}")
        print(f"Prediction: {' '.join(sample['prediction'])}")
    """)
    
    print("\n" + "=" * 70)
    print("✅ Self-test complete!")
    print("=" * 70)
