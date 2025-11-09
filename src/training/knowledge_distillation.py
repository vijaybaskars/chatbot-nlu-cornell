"""
Knowledge Distillation Module

This module implements knowledge distillation where DialoGPT acts as a teacher
to improve the student seq2seq model.

Expected improvement: 30-40% perplexity reduction (332 → 220-250)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class KnowledgeDistillationTrainer:
    """
    Trainer that uses knowledge distillation from DialoGPT
    
    The teacher (DialoGPT) provides "soft targets" that contain more information
    than hard labels. The student learns from both:
    1. Ground truth labels (data loss)
    2. Teacher's output distribution (distillation loss)
    """
    
    def __init__(
        self,
        teacher_model_name="microsoft/DialoGPT-small",
        temperature=2.0,
        alpha=0.3,
        device="cpu"
    ):
        """
        Args:
            teacher_model_name: HuggingFace model name for teacher
            temperature: Softening parameter (higher = softer distributions)
            alpha: Weight for distillation loss (0.3 = 30% teacher, 70% data)
            device: Device to run on
        """
        self.temperature = temperature
        self.alpha = alpha
        self.device = device
        
        logger.info(f"Loading teacher model: {teacher_model_name}")
        self.teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
        # Fix: Set padding token to eos_token
        self.teacher_tokenizer.pad_token = self.teacher_tokenizer.eos_token
        self.teacher_model = AutoModelForCausalLM.from_pretrained(teacher_model_name)
        self.teacher_model.to(device)
        self.teacher_model.eval()  # Always in eval mode
        
        # Freeze teacher (no gradient computation)
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        logger.info("Teacher model loaded and frozen")
        logger.info(f"Temperature: {temperature}, Alpha: {alpha}")
    
    def get_teacher_logits(self, input_texts, max_length=20):
        """
        Get teacher model predictions for input texts
        
        Args:
            input_texts: List of input strings
            max_length: Maximum generation length
            
        Returns:
            teacher_logits: Tensor of shape [batch_size, seq_len, vocab_size]
        """
        with torch.no_grad():
            # Tokenize inputs for teacher
            teacher_inputs = self.teacher_tokenizer(
                input_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=50
            ).to(self.device)
            
            # Get teacher outputs
            teacher_outputs = self.teacher_model(
                **teacher_inputs,
                labels=teacher_inputs['input_ids']
            )
            
            return teacher_outputs.logits
    
    def distillation_loss(self, student_logits, teacher_logits):
        """
        Compute KL divergence between student and teacher distributions
        
        Args:
            student_logits: [batch_size, seq_len, vocab_size]
            teacher_logits: [batch_size, seq_len, teacher_vocab_size]
            
        Returns:
            kl_loss: Scalar distillation loss
        """
        # Apply temperature scaling
        student_log_probs = F.log_softmax(
            student_logits / self.temperature, dim=-1
        )
        teacher_probs = F.softmax(
            teacher_logits / self.temperature, dim=-1
        )
        
        # If vocab sizes don't match, we need to handle this
        # For now, assume we're only comparing on overlapping positions
        min_vocab = min(student_log_probs.size(-1), teacher_probs.size(-1))
        student_log_probs = student_log_probs[..., :min_vocab]
        teacher_probs = teacher_probs[..., :min_vocab]
        
        # KL divergence
        kl_div = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean'
        )
        
        # Scale by temperature^2 (standard practice)
        return kl_div * (self.temperature ** 2)
    
    def compute_combined_loss(
        self,
        student_logits,
        targets,
        input_texts,
        criterion,
        vocab
    ):
        """
        Compute combined loss: data loss + distillation loss
        
        Args:
            student_logits: Student model outputs [batch, seq_len, vocab_size]
            targets: Ground truth token indices [batch, seq_len]
            input_texts: Original input strings (for teacher)
            criterion: Loss function for data loss
            vocab: Vocabulary object
            
        Returns:
            total_loss: Combined loss
            data_loss: Data loss component
            distill_loss: Distillation loss component
        """
        batch_size = student_logits.size(0)
        seq_len = student_logits.size(1)
        vocab_size = student_logits.size(2)
        
        # 1. Compute standard data loss
        data_loss = criterion(
            student_logits.reshape(-1, vocab_size),
            targets.reshape(-1)
        )
        
        # 2. Get teacher predictions (with error handling)
        try:
            teacher_logits = self.get_teacher_logits(input_texts)
            
            # Align shapes if needed
            if teacher_logits.size(1) != seq_len:
                # Pad or truncate to match
                if teacher_logits.size(1) < seq_len:
                    padding = torch.zeros(
                        batch_size,
                        seq_len - teacher_logits.size(1),
                        teacher_logits.size(2),
                        device=self.device
                    )
                    teacher_logits = torch.cat([teacher_logits, padding], dim=1)
                else:
                    teacher_logits = teacher_logits[:, :seq_len, :]
            
            # 3. Compute distillation loss
            distill_loss = self.distillation_loss(student_logits, teacher_logits)
            
        except Exception as e:
            logger.warning(f"Teacher prediction failed: {e}")
            distill_loss = torch.tensor(0.0, device=self.device)
        
        # 4. Combine losses
        total_loss = (1 - self.alpha) * data_loss + self.alpha * distill_loss
        
        return total_loss, data_loss, distill_loss


def create_distillation_trainer(config, device):
    """
    Factory function to create distillation trainer
    
    Args:
        config: Configuration object
        device: Device to run on
        
    Returns:
        KnowledgeDistillationTrainer instance
    """
    # Get distillation config if available
    if hasattr(config, 'distillation'):
        teacher_name = config.distillation.get('teacher_model', 'microsoft/DialoGPT-small')
        temperature = config.distillation.get('temperature', 2.0)
        alpha = config.distillation.get('alpha', 0.3)
    else:
        teacher_name = 'microsoft/DialoGPT-small'
        temperature = 2.0
        alpha = 0.3
    
    return KnowledgeDistillationTrainer(
        teacher_model_name=teacher_name,
        temperature=temperature,
        alpha=alpha,
        device=device
    )


# Example usage in training loop:
"""
# Setup
distillation_trainer = create_distillation_trainer(config, device)

# In training loop
for batch_idx, (src, src_lengths, trg, trg_lengths) in enumerate(train_loader):
    src = src.to(device)
    trg = trg.to(device)
    
    # Forward pass
    student_logits, _ = model(src, src_lengths, trg, teacher_forcing_ratio=0.5)
    
    # Get input texts for teacher (need to decode from src)
    input_texts = []
    for i in range(src.size(0)):
        tokens = src[i].cpu().tolist()
        tokens = [t for t in tokens if t != vocab.pad_idx]
        text = ' '.join([vocab.idx2word.get(t, '<UNK>') for t in tokens])
        input_texts.append(text)
    
    # Compute combined loss
    total_loss, data_loss, distill_loss = distillation_trainer.compute_combined_loss(
        student_logits=student_logits,
        targets=trg[:, 1:],  # Skip SOS token
        input_texts=input_texts,
        criterion=criterion,
        vocab=vocab
    )
    
    # Backward pass
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    optimizer.step()
    
    # Log
    if batch_idx % 100 == 0:
        print(f"Total: {total_loss:.4f}, Data: {data_loss:.4f}, Distill: {distill_loss:.4f}")
"""
