# Step 2: Evaluator Module - Integration Guide

**Status:** ✅ Implementation Complete  
**Files Created:**
- `src/training/evaluator.py` (400+ lines)
- `tests/test_evaluator.py` (500+ lines, 15+ tests)

---

## 🚀 Quick Usage

### Basic Evaluation

```python
from src.config import load_config
from src.data.preprocessing import Vocabulary
from src.data.dataset import create_dataloaders
from src.models.encoder import create_encoder_from_config
from src.models.attention import create_attention_from_config
from src.models.decoder import create_decoder_from_config
from src.models.seq2seq import create_seq2seq_from_config
from src.utils.device import get_device
from src.training.evaluator import Evaluator
import torch

# Load everything (Phase 2 code - NO CHANGES)
config = load_config('config.yaml')
vocab = Vocabulary.load('data/processed/vocab.pkl')
_, val_loader, test_loader = create_dataloaders(config, vocab)

# Create model (Phase 2 code - NO CHANGES)
encoder = create_encoder_from_config(config, vocab)
attention = create_attention_from_config(config, 'bahdanau')
decoder = create_decoder_from_config(config, vocab, attention)
model = create_seq2seq_from_config(config, vocab, encoder, decoder)

# Load checkpoint (Phase 2 code - NO CHANGES)
device = get_device()
checkpoint = torch.load('checkpoints/best_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)

# CREATE EVALUATOR (NEW - Phase 3)
evaluator = Evaluator(model, vocab, device)

# EVALUATE (NEW - Phase 3)
results = evaluator.evaluate(
    test_loader,
    max_batches=50,  # Quick evaluation
    compute_bleu=True,
    compute_diversity=True,
    verbose=True
)

# PRINT REPORT (NEW - Phase 3)
evaluator.print_evaluation_report(results)
```

---

## 📊 Expected Output

```
Evaluating: 100%|████████████████| 50/50 [00:45<00:00,  1.1batch/s, loss=3.2456, batch=50/50]

======================================================================
EVALUATION REPORT
======================================================================

📊 Basic Metrics:
  Loss:       3.2456
  Perplexity: 25.68

✅ Accuracy:
  Token:    72.34% (15234/21067)
  Sequence: 15.20% (152/1000)

🎯 BLEU Scores:
  BLEU-1: 0.3542
  BLEU-2: 0.1823
  BLEU-3: 0.0945
  BLEU-4: 0.0512

🌈 Diversity Metrics:
  Distinct-1:  0.0823
  Distinct-2:  0.1456
  Entropy:     6.45
  Vocab Usage: 1234 unique tokens
  Avg Length:  12.3 tokens

📈 Evaluation Stats:
  Samples:  3200
  Batches:  50
  Time:     45.23s
======================================================================
```

---

## 🎯 Usage Examples

### Example 1: Quick Validation Evaluation

```python
# Fast evaluation without BLEU (faster)
results = evaluator.evaluate(
    val_loader,
    max_batches=20,
    compute_bleu=False,  # Skip BLEU for speed
    compute_diversity=False,
    verbose=True
)

print(f"Validation Loss: {results['loss']:.4f}")
print(f"Validation Perplexity: {results['perplexity']:.2f}")
```

### Example 2: Complete Test Set Evaluation

```python
# Full evaluation with all metrics
results = evaluator.evaluate(
    test_loader,
    max_batches=None,  # All batches
    compute_bleu=True,
    compute_diversity=True,
    verbose=True
)

# Save results
import json
with open('evaluation_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=float)

evaluator.print_evaluation_report(results)
```

### Example 3: Get Sample Predictions

```python
# Get 10 sample predictions for inspection
samples = evaluator.evaluate_samples(
    test_loader,
    num_samples=10,
    max_length=50
)

# Print samples
for i, sample in enumerate(samples, 1):
    print(f"\n{'='*60}")
    print(f"Sample {i}")
    print(f"{'='*60}")
    print(f"Source:     {' '.join(sample['source'])}")
    print(f"Target:     {' '.join(sample['target'])}")
    print(f"Prediction: {' '.join(sample['prediction'])}")
```

### Example 4: Compare Models

```python
# Evaluate multiple checkpoints
checkpoints = [
    'checkpoints/checkpoint_epoch_5.pt',
    'checkpoints/checkpoint_epoch_10.pt',
    'checkpoints/best_model.pt'
]

results_list = []
for ckpt_path in checkpoints:
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    results = evaluator.evaluate(
        test_loader,
        max_batches=50,
        verbose=False
    )
    results['checkpoint'] = ckpt_path
    results_list.append(results)

# Print comparison
print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)
for results in results_list:
    print(f"\n{results['checkpoint']}:")
    print(f"  Loss: {results['loss']:.4f}")
    print(f"  Perplexity: {results['perplexity']:.2f}")
    if 'bleu' in results:
        print(f"  BLEU-4: {results['bleu']['bleu']:.4f}")
```

---

## 🧪 Testing

### Run Unit Tests

```bash
cd ~/chatbot-nlu-cornell
source venv/bin/activate

# Copy files
cp ~/Downloads/evaluator.py src/training/
cp ~/Downloads/test_evaluator.py tests/

# Run tests
python -m pytest tests/test_evaluator.py -v
```

**Expected:** ~15 tests passing

### Self-Test

```bash
# Module self-test
python -m src.training.evaluator
```

---

## ✅ Verification Checklist

### Installation
- [ ] `src/training/evaluator.py` copied
- [ ] `tests/test_evaluator.py` copied
- [ ] Module imports successfully
- [ ] Tests pass

### Integration
- [ ] Works with existing model
- [ ] Works with existing DataLoader
- [ ] Produces all metrics correctly
- [ ] Report prints correctly

### Safety
- [ ] No changes to Phase 2 model files
- [ ] Checkpoint still loads
- [ ] All Phase 2 tests still pass

---

## 📋 Interface Summary

### Main Methods

**`Evaluator(model, vocab, device, pad_idx=0, sos_idx=1, eos_idx=2)`**
- Initialize evaluator with model and vocabulary

**`evaluate(dataloader, max_batches=None, compute_bleu=True, compute_diversity=True, verbose=True)`**
- Full evaluation with all metrics
- Returns dict with loss, perplexity, accuracy, BLEU, diversity

**`evaluate_samples(dataloader, num_samples=5, max_length=50)`**
- Get individual predictions for inspection
- Returns list of dicts with source, target, prediction

**`print_evaluation_report(results)`**
- Pretty print evaluation results
- Formatted with emojis and alignment

---

## 🎯 What's Next

### Step 3: Beam Search (90 min)

**After testing evaluator, proceed to:**
```
Let's implement Step 3: Beam Search

Create src/inference/beam_search.py to improve generation quality.
```

---

## 📝 Step 2 Summary

**Time Spent:** ~45 minutes  
**Files Created:** 2 (evaluator.py, test_evaluator.py)  
**Tests:** ~15 unit tests  
**Safety:** ✅ Zero model changes  
**Status:** ✅ Ready for Step 3

---

**Great progress!** 🚀 Step 2 complete!
