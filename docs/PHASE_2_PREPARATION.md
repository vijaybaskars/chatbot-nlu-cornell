# Phase 2: Model Architecture - PREPARATION GUIDE

**Prerequisites:** Phase 1 Complete ✅  
**Estimated Time:** 5-6 hours  
**Goal:** Implement Seq2Seq model with attention mechanism

---

## 📋 Phase 2 Overview

### What We'll Build

1. **Encoder Module** (`src/models/encoder.py`)
   - LSTM/GRU-based encoder
   - Bidirectional option
   - Embedding layer
   - Dropout regularization

2. **Attention Mechanism** (`src/models/attention.py`)
   - Bahdanau (additive) attention
   - Luong (multiplicative) attention options
   - Attention score computation
   - Context vector generation

3. **Decoder Module** (`src/models/decoder.py`)
   - LSTM/GRU-based decoder
   - Attention integration
   - Teacher forcing support
   - Output projection layer

4. **Seq2Seq Wrapper** (`src/models/seq2seq.py`)
   - Combines encoder + attention + decoder
   - Forward pass coordination
   - Training mode vs inference mode
   - Beam search (optional)

5. **Training Loop** (`src/training/trainer.py`)
   - Training step implementation
   - Validation step
   - Metrics computation
   - Checkpoint saving/loading

6. **Evaluation Metrics** (`src/training/metrics.py`)
   - Perplexity
   - BLEU score
   - Accuracy

---

## 🏗️ New Directory Structure for Phase 2

```
chatbot-nlu-cornell/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoder.py           # NEW - Encoder module
│   │   ├── decoder.py           # NEW - Decoder module
│   │   ├── attention.py         # NEW - Attention mechanism
│   │   └── seq2seq.py           # NEW - Seq2Seq wrapper
│   │
│   └── training/
│       ├── __init__.py
│       ├── trainer.py           # NEW - Training loop
│       ├── metrics.py           # NEW - Evaluation metrics
│       └── checkpoint.py        # NEW - Checkpoint management
│
├── scripts/
│   ├── train.py                 # NEW - Training script
│   └── evaluate.py              # NEW - Evaluation script
│
└── tests/
    ├── test_encoder.py          # NEW - Encoder tests
    ├── test_decoder.py          # NEW - Decoder tests
    └── test_seq2seq.py          # NEW - Model tests
```

---

## 🔗 Interface Contracts (From Phase 1)

### DataLoader Output
```python
# What you'll receive from train_loader, val_loader, test_loader
for inputs, input_lengths, outputs, output_lengths in dataloader:
    # inputs: [batch_size, max_input_seq_len] - padded input sequences
    # input_lengths: [batch_size] - actual lengths before padding
    # outputs: [batch_size, max_output_seq_len] - padded target sequences
    # output_lengths: [batch_size] - actual lengths before padding
    
    # Example shapes with batch_size=64:
    # inputs: torch.Size([64, 21])
    # input_lengths: torch.Size([64])
    # outputs: torch.Size([64, 22])
    # output_lengths: torch.Size([64])
```

### Vocabulary Interface
```python
from src.data.preprocessing import Vocabulary

vocab = Vocabulary.load("data/processed/vocab.pkl")

# Essential attributes
vocab.pad_idx  # 0 - Use for padding mask
vocab.sos_idx  # 1 - Use to start decoder
vocab.eos_idx  # 2 - Use to end sequences
vocab.unk_idx  # 3 - Unknown token index
len(vocab)     # 10004 - Vocabulary size for embedding layer

# Methods available
vocab.encode(tokens, add_sos=True, add_eos=True)  # For inference
vocab.decode(indices, remove_special=True)         # For output display
```

### Configuration Access
```python
from src.config import load_config

config = load_config("config.yaml")

# Model hyperparameters (already defined in Phase 1)
config.model.embedding_dim      # 256
config.model.hidden_dim         # 512
config.model.num_layers         # 2
config.model.dropout            # 0.1
config.model.bidirectional      # False

# Training hyperparameters
config.training.batch_size           # 64
config.training.num_epochs           # 10
config.training.learning_rate        # 0.001
config.training.gradient_clip        # 1.0
config.training.teacher_forcing_ratio # 0.5
config.training.optimizer            # "adam"
config.training.weight_decay         # 0.0001

# Device
from src.utils.device import get_device
device = get_device(config)  # Auto-detects MPS/CUDA/CPU
```

---

## 🎯 Phase 2 Implementation Plan

### Step 1: Encoder (45 min)
- Create `src/models/encoder.py`
- Implement LSTM-based encoder
- Add embedding layer
- Test with sample batch

### Step 2: Attention (60 min)
- Create `src/models/attention.py`
- Implement Bahdanau attention
- Compute attention scores
- Generate context vectors
- Test attention weights

### Step 3: Decoder (60 min)
- Create `src/models/decoder.py`
- Implement LSTM-based decoder with attention
- Add teacher forcing support
- Test with encoder outputs

### Step 4: Seq2Seq Wrapper (45 min)
- Create `src/models/seq2seq.py`
- Combine encoder + attention + decoder
- Implement forward pass
- Handle training vs inference mode

### Step 5: Training Loop (90 min)
- Create `src/training/trainer.py`
- Implement training step
- Implement validation step
- Add progress tracking
- Test one epoch

### Step 6: Metrics & Evaluation (45 min)
- Create `src/training/metrics.py`
- Implement perplexity
- Implement BLEU score
- Test metrics computation

### Step 7: Integration & Testing (60 min)
- Create `scripts/train.py`
- Create `scripts/evaluate.py`
- End-to-end training test
- Checkpoint saving/loading

**Total:** ~6 hours

---

## 🔧 Technical Specifications

### Encoder Architecture
```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, 
                 num_layers, dropout):
        # Input: [batch_size, seq_len]
        # Output: 
        #   - outputs: [batch_size, seq_len, hidden_dim]
        #   - hidden: [num_layers, batch_size, hidden_dim]
        #   - cell: [num_layers, batch_size, hidden_dim]
```

### Attention Mechanism
```python
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        # Input:
        #   - encoder_outputs: [batch_size, seq_len, hidden_dim]
        #   - decoder_hidden: [batch_size, hidden_dim]
        # Output:
        #   - context: [batch_size, hidden_dim]
        #   - attention_weights: [batch_size, seq_len]
```

### Decoder Architecture
```python
class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim,
                 num_layers, dropout, attention):
        # Input: 
        #   - input: [batch_size] (one token at a time)
        #   - hidden: [num_layers, batch_size, hidden_dim]
        #   - encoder_outputs: [batch_size, seq_len, hidden_dim]
        # Output:
        #   - output: [batch_size, vocab_size] (logits)
        #   - hidden: [num_layers, batch_size, hidden_dim]
        #   - attention_weights: [batch_size, seq_len]
```

### Loss Function
```python
# Use CrossEntropyLoss with ignore_index for padding
criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
```

---

## 📊 Expected Performance Metrics

### Training Targets (10 epochs)
- **Initial Loss:** ~9.0 (random baseline)
- **After 1 epoch:** ~6.0
- **After 5 epochs:** ~4.0
- **After 10 epochs:** ~3.0-3.5
- **Training time per epoch:** ~5-10 minutes on M4

### Validation Metrics
- **Perplexity:** Start ~8000, target <50 after 10 epochs
- **BLEU score:** Start ~0.01, target >0.10 after 10 epochs
- **Validation loss:** Should track training loss closely

### Inference Speed (M4 MPS)
- **Single prediction:** <100ms
- **Batch of 64:** <500ms

---

## ⚠️ Common Pitfalls to Avoid

### 1. Dimension Mismatches
```python
# ❌ WRONG
decoder_hidden = encoder_hidden  # Different shapes if bidirectional

# ✅ CORRECT
if encoder.bidirectional:
    decoder_hidden = self._bridge(encoder_hidden)
```

### 2. Padding Mask
```python
# ❌ WRONG - Including padding in attention
attention_scores = torch.bmm(query, keys)

# ✅ CORRECT - Mask padding tokens
mask = (inputs == vocab.pad_idx)
attention_scores.masked_fill_(mask.unsqueeze(1), -1e9)
```

### 3. Teacher Forcing
```python
# ❌ WRONG - Always using teacher forcing
decoder_input = target[:, t]

# ✅ CORRECT - Probabilistic teacher forcing
use_teacher_forcing = random.random() < teacher_forcing_ratio
decoder_input = target[:, t] if use_teacher_forcing else output.argmax(1)
```

### 4. Device Placement
```python
# ❌ WRONG - Forgetting to move data to device
loss = criterion(output, target)

# ✅ CORRECT - Move everything to device
inputs = inputs.to(device)
targets = targets.to(device)
loss = criterion(output, target)
```

### 5. Gradient Clipping
```python
# ❌ WRONG - Clipping after optimizer step
optimizer.step()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# ✅ CORRECT - Clip before optimizer step
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

---

## 🧪 Testing Strategy

### Unit Tests
```python
# Test each component independently
test_encoder_forward_pass()
test_attention_weights_sum_to_one()
test_decoder_output_shape()
test_seq2seq_training_mode()
```

### Integration Tests
```python
# Test combined system
test_end_to_end_forward_pass()
test_backward_pass_gradients()
test_checkpoint_save_load()
```

### Sanity Checks
```python
# Overfit on small dataset (should reach ~0 loss)
# Check attention weights visualization
# Verify generated sequences make sense
```

---

## 📝 Checklist for Starting Phase 2

### Before Starting
- [ ] Phase 1 complete and committed
- [ ] Git tag `v0.2-data-pipeline` created
- [ ] `data/processed/vocab.pkl` exists
- [ ] DataLoaders tested and working
- [ ] Config file has model & training sections
- [ ] Virtual environment activated
- [ ] This document loaded in new chat

### Files to Create in Phase 2
- [ ] `src/models/__init__.py`
- [ ] `src/models/encoder.py`
- [ ] `src/models/attention.py`
- [ ] `src/models/decoder.py`
- [ ] `src/models/seq2seq.py`
- [ ] `src/training/__init__.py`
- [ ] `src/training/trainer.py`
- [ ] `src/training/metrics.py`
- [ ] `src/training/checkpoint.py`
- [ ] `scripts/train.py`
- [ ] `scripts/evaluate.py`
- [ ] `tests/test_encoder.py`
- [ ] `tests/test_decoder.py`
- [ ] `tests/test_seq2seq.py`

### Expected Outputs After Phase 2
- [ ] Trained model checkpoint
- [ ] Training logs and metrics
- [ ] Validation results
- [ ] Sample generated conversations
- [ ] W&B experiment dashboard (optional)

---

## 🚀 Starting Phase 2

### Command to Start New Chat
```
Load project context from:
- PHASE_1_COMPLETE.md (this provides all Phase 1 details)
- PHASE_2_PREPARATION.md (this file)
- config.yaml (current configuration)

Request: "I've completed Phase 1 of my chatbot project. Please help me 
implement Phase 2: Model Architecture. I have the data pipeline ready, 
vocabulary built, and DataLoaders working. Let's start with the Encoder module."
```

### Information to Provide in New Chat
1. **Phase 1 Status:** Complete ✅
2. **Current Git Tag:** v0.2-data-pipeline
3. **Vocabulary Size:** 10,004 words
4. **Data Ready:** 97,648 train / 12,206 val / 12,206 test pairs
5. **Device:** Apple M4 with MPS
6. **Python Version:** 3.13
7. **PyTorch Version:** 2.9.0

### First Request for Phase 2
```
"I've completed Phase 1 of building a seq2seq chatbot using the Cornell 
Movie Dialogues corpus. The data pipeline is complete with:
- 122,060 conversation pairs processed
- 10,004 word vocabulary built
- PyTorch DataLoaders working with MPS acceleration

Please help me implement Phase 2, starting with the Encoder module. 
I'm using:
- Config-based architecture (embedding_dim=256, hidden_dim=512)
- LSTM-based encoder/decoder
- Bahdanau attention mechanism
- Apple M4 with MPS acceleration

Let's begin with creating src/models/encoder.py"
```

---

## 🎓 Key Concepts for Phase 2

### 1. Sequence-to-Sequence Architecture
- Encoder processes input sequence into fixed representation
- Decoder generates output sequence one token at a time
- Attention allows decoder to focus on relevant input parts

### 2. Teacher Forcing
- Training: Use ground truth as decoder input
- Inference: Use model's own predictions
- Scheduled sampling: Gradually reduce teacher forcing

### 3. Attention Mechanism
- Computes relevance of each encoder state to current decoder state
- Generates context vector as weighted sum
- Helps with long sequences and alignment

### 4. Padding & Masking
- Sequences padded to same length for batching
- Attention should ignore padding tokens
- Loss calculation should ignore padding tokens

### 5. Hidden State Management
- Encoder final state initializes decoder
- Bidirectional encoder requires state transformation
- LSTM has both hidden and cell states

---

## 📚 Reference Resources

### PyTorch Documentation
- `nn.LSTM`: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- `nn.Embedding`: https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
- `nn.CrossEntropyLoss`: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

### Attention Mechanisms
- Bahdanau et al. (2015): "Neural Machine Translation by Jointly Learning to Align and Translate"
- Luong et al. (2015): "Effective Approaches to Attention-based Neural Machine Translation"

### Best Practices
- Gradient clipping for RNNs
- Dropout for regularization
- Layer normalization (optional)
- Beam search for inference (optional)

---

## ✅ Final Checklist

Before starting Phase 2, ensure:
- [x] Phase 1 complete
- [x] Git committed and tagged
- [x] Documentation read and understood
- [x] Config file reviewed
- [x] Vocabulary and DataLoaders tested
- [ ] New chat started with context loaded
- [ ] Ready to implement Encoder module

---

**You're ready to start Phase 2! Good luck!** 🚀

---

*Document Version: 1.0*  
*Last Updated: November 6, 2025*  
*Prepared for: Seamless Phase 1 → Phase 2 Transition*

