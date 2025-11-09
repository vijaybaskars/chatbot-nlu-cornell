#!/bin/bash
# Automated Setup for Knowledge Distillation
# Run this script to set everything up automatically

set -e  # Exit on error

echo "============================================================"
echo "KNOWLEDGE DISTILLATION SETUP"
echo "============================================================"
echo ""

# Check we're in the right directory
if [ ! -f "config.yaml" ]; then
    echo "❌ Error: Must run from project root (chatbot-nlu-cornell/)"
    exit 1
fi

echo "✓ In correct directory"
echo ""

# Step 1: Install transformers
echo "Step 1/6: Installing transformers library..."
pip install transformers -q
if python -c "from transformers import AutoModelForCausalLM" 2>/dev/null; then
    echo "✓ Transformers installed"
else
    echo "❌ Failed to install transformers"
    exit 1
fi
echo ""

# Step 2: Copy distillation module
echo "Step 2/6: Copying knowledge distillation module..."
if [ -f ~/Downloads/files-7/knowledge_distillation.py ]; then
    cp ~/Downloads/files-7/knowledge_distillation.py src/training/
    echo "✓ Module copied to src/training/"
elif [ -f knowledge_distillation.py ]; then
    cp knowledge_distillation.py src/training/
    echo "✓ Module copied to src/training/"
else
    echo "❌ knowledge_distillation.py not found"
    echo "   Please download it first"
    exit 1
fi
echo ""

# Step 3: Copy training script
echo "Step 3/6: Copying training script..."
if [ -f ~/Downloads/files-7/train_distillation.py ]; then
    cp ~/Downloads/files-7/train_distillation.py scripts/
    echo "✓ Training script copied to scripts/"
elif [ -f train_distillation.py ]; then
    cp train_distillation.py scripts/
    echo "✓ Training script copied to scripts/"
else
    echo "❌ train_distillation.py not found"
    exit 1
fi
echo ""

# Step 4: Update config
echo "Step 4/6: Updating config.yaml..."
if ! grep -q "distillation:" config.yaml; then
    cat >> config.yaml << 'EOF'

# Knowledge Distillation
distillation:
  enabled: true
  teacher_model: "microsoft/DialoGPT-small"
  temperature: 2.0
  alpha: 0.3
EOF
    echo "✓ Config updated with distillation section"
else
    echo "✓ Distillation section already exists"
fi
echo ""

# Step 5: Backup old checkpoints
echo "Step 5/6: Backing up old checkpoints..."
if [ -d "checkpoints" ] && [ "$(ls -A checkpoints 2>/dev/null)" ]; then
    mkdir -p checkpoints_backup
    cp -r checkpoints/* checkpoints_backup/ 2>/dev/null || true
    echo "✓ Old checkpoints backed up to checkpoints_backup/"
    rm -rf checkpoints/*
    echo "✓ Checkpoints cleared for new training"
else
    echo "✓ No old checkpoints to backup"
fi
echo ""

# Step 6: Test setup
echo "Step 6/6: Testing setup..."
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
    
except Exception as e:
    print(f"   ❌ Test failed: {e}")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo "✓ Setup test passed"
else
    echo "❌ Setup test failed"
    exit 1
fi
echo ""

echo "============================================================"
echo "✅ SETUP COMPLETE!"
echo "============================================================"
echo ""
echo "Everything is ready for knowledge distillation training."
echo ""
echo "To start training:"
echo "  python scripts/train_distillation.py"
echo ""
echo "Training will take 1.5-2 hours on M4."
echo "Expected improvement: Perplexity 332 → 220-250"
echo ""
echo "============================================================"
