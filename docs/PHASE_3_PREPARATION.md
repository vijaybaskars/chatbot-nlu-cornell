# Phase 3: Advanced Training & Deployment - PREPARATION GUIDE

**Prerequisites:** Phase 2 Complete ✅  
**Estimated Time:** 4-6 hours  
**Goal:** Advanced training strategies, evaluation, and deployment preparation

---

## 📋 Phase 3 Overview

### What We'll Build

1. **Advanced Training Strategies**
   - Learning rate scheduling
   - Early stopping
   - Model checkpointing improvements
   - Training visualization

2. **Enhanced Evaluation**
   - BLEU score calculation
   - Perplexity tracking
   - Attention visualization
   - Conversation quality metrics

3. **Beam Search**
   - Implement beam search for better generation
   - Compare greedy vs beam search results

4. **Model Analysis**
   - Attention weight visualization
   - Error analysis
   - Performance benchmarking

5. **Deployment Preparation**
   - Model export (ONNX optional)
   - API endpoint setup
   - Documentation

---

## 🎯 Prerequisites Checklist

Before starting Phase 3, ensure:

### Files Exist
- [ ] `src/models/encoder.py`
- [ ] `src/models/attention.py`
- [ ] `src/models/decoder.py`
- [ ] `src/models/seq2seq.py`
- [ ] `scripts/train.py`
- [ ] `scripts/evaluate.py`
- [ ] `data/processed/vocab.pkl`
- [ ] `config.yaml`

### Model Training Complete
- [ ] Trained for at least 3 epochs
- [ ] Checkpoint exists: `checkpoints/best_model.pt`
- [ ] Model generates responses (even if basic)

### All Tests Pass
```bash
python -m pytest tests/ -v
# Should show: 41/41 passed
```

### Git Status Clean
```bash
git status
# Should show: working tree clean
git tag -l
# Should show: v0.3-model-complete
```

---

## 🗂️ Phase 3 File Structure (To Be Created)

```
chatbot-nlu-cornell/
├── src/
│   ├── training/                    # NEW in Phase 3
│   │   ├── __init__.py
│   │   ├── trainer.py               # Advanced trainer class
│   │   ├── metrics.py               # BLEU, perplexity, etc.
│   │   ├── callbacks.py             # Early stopping, LR scheduler
│   │   └── visualization.py         # Training plots
│   │
│   ├── evaluation/                  # NEW in Phase 3
│   │   ├── __init__.py
│   │   ├── bleu.py                  # BLEU score calculation
│   │   ├── attention_viz.py         # Attention visualization
│   │   └── error_analysis.py        # Error analysis tools
│   │
│   └── inference/                   # NEW in Phase 3
│       ├── __init__.py
│       ├── beam_search.py           # Beam search implementation
│       └── generator.py             # Enhanced generation
│
├── scripts/
│   ├── train_advanced.py            # NEW: Advanced training script
│   ├── evaluate_advanced.py         # NEW: Comprehensive evaluation
│   ├── visualize_attention.py       # NEW: Attention visualization
│   └── benchmark.py                 # NEW: Performance benchmarking
│
├── notebooks/                       # NEW in Phase 3
│   ├── 01_model_analysis.ipynb      # Model analysis
│   ├── 02_error_analysis.ipynb      # Error patterns
│   └── 03_attention_viz.ipynb       # Attention visualization
│
└── deployment/                      # NEW in Phase 3
    ├── app.py                       # Flask/FastAPI app
    ├── requirements_deploy.txt      # Deployment requirements
    └── README_DEPLOY.md             # Deployment guide
```

---

## 🔗 Interface Contracts (From Phase 2)

These interfaces MUST NOT change in Phase 3 to ensure compatibility:

### 1. Model Initialization (DO NOT CHANGE)
```python
# Phase 2 pattern - Phase 3 MUST use this
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config

encoder = create_encoder_from_config(config, vocab)
attention = create_attention_from_config(config, 'bahdanau')
decoder = create_decoder_from_config(config, vocab, attention)
model = create_seq2seq_from_config(config, vocab, encoder, decoder)
```

### 2. Model Forward Pass (DO NOT CHANGE)
```python
# Training mode
outputs, attention_weights = model(src, src_lengths, trg, teacher_forcing_ratio=0.5)
# outputs: [batch_size, trg_len, vocab_size]
# attention_weights: [batch_size, trg_len, actual_src_len]

# Inference mode
predictions = model.generate(src, src_lengths, max_length=20)
# predictions: [batch_size, generated_len]
```

### 3. Checkpoint Format (DO NOT CHANGE)
```python
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_loss': train_loss,
    'val_loss': val_loss,
}
```

### 4. Vocabulary Interface (DO NOT CHANGE)
```python
vocab = Vocabulary.load('data/processed/vocab.pkl')
vocab.pad_idx  # 0
vocab.sos_idx  # 1
vocab.eos_idx  # 2
vocab.unk_idx  # 3
len(vocab)     # 10004
```

---

## 🎯 Phase 3 Implementation Plan

### Step 1: Advanced Metrics (60 min)
**File:** `src/training/metrics.py`

**What to implement:**
- BLEU score calculation (sacrebleu library)
- Perplexity tracking
- Token accuracy
- Sequence accuracy

**Interface:**
```python
from src.training.metrics import compute_bleu, compute_perplexity

bleu = compute_bleu(predictions, targets, vocab)
ppl = compute_perplexity(loss)
```

### Step 2: Training Callbacks (45 min)
**File:** `src/training/callbacks.py`

**What to implement:**
- Early stopping callback
- Learning rate scheduler
- Best model saver
- Training progress logger

**Interface:**
```python
from src.training.callbacks import EarlyStopping, LRScheduler

early_stop = EarlyStopping(patience=3)
lr_scheduler = LRScheduler(optimizer, mode='min', patience=2)
```

### Step 3: Beam Search (60 min)
**File:** `src/inference/beam_search.py`

**What to implement:**
- Beam search generation
- Top-k sampling
- Nucleus sampling

**Interface:**
```python
from src.inference.beam_search import beam_search_generate

predictions = beam_search_generate(model, src, src_lengths, beam_width=5)
```

### Step 4: Attention Visualization (45 min)
**File:** `src/evaluation/attention_viz.py`

**What to implement:**
- Heatmap visualization
- Save as images
- Interactive plots

### Step 5: Advanced Training Script (60 min)
**File:** `scripts/train_advanced.py`

**Enhancements over Phase 2:**
- Use new metrics
- Add callbacks
- Better logging
- Experiment tracking

### Step 6: Comprehensive Evaluation (45 min)
**File:** `scripts/evaluate_advanced.py`

**What to add:**
- BLEU scores on test set
- Attention visualization
- Error analysis
- Performance benchmarks

### Step 7: Deployment Setup (60 min)
**Files:** `deployment/`

**What to create:**
- Simple Flask/FastAPI endpoint
- Dockerfile (optional)
- Deployment README

**Total:** ~6 hours

---

## 🚨 Critical Migration Rules for Phase 3

### Rule 1: Never Modify Phase 2 Core Files
**DO NOT modify these files in Phase 3:**
- `src/models/encoder.py`
- `src/models/attention.py`
- `src/models/decoder.py`
- `src/models/seq2seq.py`

**Why:** Breaking changes will cause checkpoints to fail

### Rule 2: Extend, Don't Replace
```python
# ✅ CORRECT - Extend existing functionality
from src.models.seq2seq import Seq2Seq

class Seq2SeqWithBeamSearch(Seq2Seq):
    def beam_search_generate(self, src, beam_width=5):
        # New functionality
        pass

# ❌ WRONG - Replacing core functionality
class Seq2Seq(nn.Module):  # Don't redefine!
    def generate(self, src):
        # Different implementation
        pass
```

### Rule 3: Checkpoint Compatibility
```python
# ✅ CORRECT - Load Phase 2 checkpoint
checkpoint = torch.load('checkpoints/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])  # Must work!

# Phase 3 can add new fields
checkpoint['bleu_score'] = bleu  # OK to add
checkpoint['beam_width'] = 5     # OK to add
```

### Rule 4: Config Backwards Compatibility
```python
# Phase 3 config additions (backwards compatible)
training:
  # Phase 2 settings (keep these!)
  batch_size: 64
  learning_rate: 0.001
  
  # Phase 3 additions (new!)
  lr_scheduler:
    type: "ReduceLROnPlateau"
    patience: 2
  early_stopping:
    patience: 3
```

---

## 📋 Pre-Phase 3 Verification

Run these commands before starting Phase 3:

### 1. Verify Phase 2 Model Works
```bash
python -c "
import torch
from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config

config = load_config('config.yaml')
vocab = Vocabulary.load('data/processed/vocab.pkl')

encoder = create_encoder_from_config(config, vocab)
attention = create_attention_from_config(config, 'bahdanau')
decoder = create_decoder_from_config(config, vocab, attention)
model = create_seq2seq_from_config(config, vocab, encoder, decoder)

print('✅ Phase 2 model creation works')
print(f'   Parameters: {sum(p.numel() for p in model.parameters()):,}')
"
```

### 2. Verify Checkpoint Exists
```bash
python -c "
from pathlib import Path
import torch

checkpoint_path = Path('checkpoints/best_model.pt')
if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    print('✅ Checkpoint found')
    print(f'   Epoch: {checkpoint.get(\"epoch\", \"N/A\")}')
    print(f'   Val Loss: {checkpoint.get(\"val_loss\", \"N/A\")}')
else:
    print('❌ No checkpoint found - train model first!')
"
```

### 3. Verify All Tests Pass
```bash
python -m pytest tests/ -v --tb=short
```

### 4. Create Git Tag
```bash
git add .
git commit -m "Phase 2 complete - ready for Phase 3"
git tag -a v0.3-model-complete -m "Phase 2: Model Architecture Complete"
git tag -l
```

---

## 🚀 Starting Phase 3 in New Chat

### Step 1: Save This Document
```bash
# Save to project
cp ~/Downloads/PHASE_2_COMPLETE.md docs/
cp ~/Downloads/PHASE_3_PREPARATION.md docs/
```

### Step 2: Commit Documentation
```bash
git add docs/PHASE_2_COMPLETE.md docs/PHASE_3_PREPARATION.md
git commit -m "docs: Add Phase 2 completion and Phase 3 preparation docs"
```

### Step 3: Create Handoff Package
```bash
# Create handoff directory
mkdir -p ~/phase3_handoff

# Copy essential files
cp docs/PHASE_2_COMPLETE.md ~/phase3_handoff/
cp docs/PHASE_3_PREPARATION.md ~/phase3_handoff/
cp config.yaml ~/phase3_handoff/

# Create summary
cat > ~/phase3_handoff/README.txt << 'EOF'
Phase 2 → Phase 3 Handoff Package

Files Included:
1. PHASE_2_COMPLETE.md - Complete Phase 2 documentation
2. PHASE_3_PREPARATION.md - Phase 3 implementation guide
3. config.yaml - Current configuration

Project Status:
✅ Phase 1: Data pipeline (122K pairs, 10K vocab)
✅ Phase 2: Model architecture (19.2M params, 73MB)
⏭️ Phase 3: Advanced training & deployment

Next Steps:
1. Upload PHASE_2_COMPLETE.md to new chat
2. Upload PHASE_3_PREPARATION.md to new chat
3. Say: "I've completed Phase 2 of my seq2seq chatbot. 
   Please help me implement Phase 3 starting with advanced metrics."
EOF

echo "✅ Handoff package created in ~/phase3_handoff/"
ls -lh ~/phase3_handoff/
```

### Step 4: New Chat Template

**Upload to new chat:**
- `PHASE_2_COMPLETE.md`
- `PHASE_3_PREPARATION.md`

**First message:**
```
I've completed Phase 2 of my seq2seq chatbot project. I'm attaching:

1. PHASE_2_COMPLETE.md - Complete documentation of what's built
2. PHASE_3_PREPARATION.md - Implementation plan for Phase 3

Current Status:
✅ Complete model: Encoder (6.2M) + Attention (525K) + Decoder (13M) = 19.2M params
✅ Training script with checkpointing
✅ Evaluation script with interactive chat
✅ All 41 unit tests passing
✅ Model trained for 3 epochs, checkpoints saved
✅ Working on Apple M4 MPS

Phase 3 Goals:
- Advanced metrics (BLEU, perplexity)
- Beam search generation
- Training improvements (LR scheduling, early stopping)
- Attention visualization
- Deployment preparation

Let's start Phase 3 with implementing advanced metrics (Step 1 in PHASE_3_PREPARATION.md).

CRITICAL: All Phase 2 model files MUST NOT be modified to ensure checkpoint compatibility.
```

---

## ✅ Phase 3 Success Criteria

After Phase 3, you should have:

- [ ] BLEU score evaluation
- [ ] Beam search implementation
- [ ] Learning rate scheduling
- [ ] Early stopping
- [ ] Attention visualizations
- [ ] Comprehensive evaluation report
- [ ] Deployment-ready model
- [ ] API endpoint (optional)

---

## 🎯 Quick Reference

### Phase 2 Key Numbers
- **Total parameters:** 19,183,892
- **Model size:** 73.18 MB
- **Vocab size:** 10,004 words
- **Training pairs:** 97,648
- **Val pairs:** 12,206

### Important Paths
- **Model files:** `src/models/`
- **Training script:** `scripts/train.py`
- **Checkpoints:** `checkpoints/best_model.pt`
- **Vocabulary:** `data/processed/vocab.pkl`
- **Config:** `config.yaml`

### Essential Commands
```bash
# Load model
python scripts/evaluate.py --mode chat

# Train more
python scripts/train.py

# Run tests
python -m pytest tests/ -v

# Check status
git status
git log --oneline -5
```

---

**Ready for Phase 3!** 🚀

---

*Document Version: 1.0*  
*Last Updated: November 7, 2025*  
*Purpose: Seamless Phase 2 → Phase 3 Transition*
