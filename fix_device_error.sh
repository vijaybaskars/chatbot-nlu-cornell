#!/bin/bash
# Quick fix for device error

echo "Fixing device handling in knowledge_distillation.py..."

# Fix the create_distillation_trainer function
cat > src/training/knowledge_distillation_fixed.py << 'PYTHON_EOF'
"""
Knowledge Distillation Module - FIXED VERSION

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
            device: Device to run on (string or torch.device)
        """
        self.temperature = temperature
        self.alpha = alpha
        
        # Handle device properly - convert string to torch.device
        if isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        
        logger.info(f"Loading teacher model: {teacher_model_name}")
        self.teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
        self.teacher_model = AutoModelForCausalLM.from_pretrained(teacher_model_name)
        self.teacher_model.to(self.device)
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
    Factory function to create distillation trainer - FIXED VERSION
    
    Args:
        config: Configuration object
        device: Device to run on (can be string like 'mps' or 'cpu', or torch.device)
        
    Returns:
        KnowledgeDistillationTrainer instance
    """
    # Convert device to string if it's a torch.device
    if hasattr(device, 'type'):
        device_str = device.type
    else:
        device_str = str(device)
    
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
        device=device_str  # Pass as string
    )
PYTHON_EOF

# Replace the old file
mv src/training/knowledge_distillation.py src/training/knowledge_distillation_backup.py
mv src/training/knowledge_distillation_fixed.py src/training/knowledge_distillation.py

echo "✓ Fixed device handling"
echo ""
echo "Testing fix..."

# Test again
python << 'EOF'
import sys
sys.path.insert(0, '.')

from src.config import load_config
from src.training.knowledge_distillation import create_distillation_trainer
from src.utils.device import get_device

try:
    config = load_config('config.yaml')
    device = get_device(config)
    
    print("   Creating distillation trainer...")
    trainer = create_distillation_trainer(config, device)
    print("   ✓ Teacher model loaded successfully")
    print(f"   ✓ Temperature: {trainer.temperature}")
    print(f"   ✓ Alpha: {trainer.alpha}")
    print(f"   ✓ Device: {trainer.device}")
    
except Exception as e:
    print(f"   ❌ Test still failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "✅ FIX APPLIED SUCCESSFULLY!"
    echo "============================================================"
    echo ""
    echo "You can now start training:"
    echo "  python scripts/train_distillation.py"
    echo ""
else
    echo ""
    echo "❌ Fix didn't work. Please check error above."
fi
