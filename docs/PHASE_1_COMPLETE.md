# Phase 1: Data Pipeline - COMPLETION SUMMARY

**Date Completed:** November 6, 2025  
**Status:** ✅ COMPLETE AND TESTED  
**Git Tag:** v0.2-data-pipeline  
**Time Spent:** ~1 hour

---

## 📋 Executive Summary

Successfully implemented a complete data processing pipeline for the Cornell Movie Dialogues Corpus. All components tested and working correctly on Apple M4 with MPS acceleration.

### Key Achievements
- ✅ Downloaded and processed 304,446 movie dialogue lines
- ✅ Created 122,060 conversation pairs for training
- ✅ Built vocabulary with 10,004 words
- ✅ Implemented PyTorch Dataset and DataLoader
- ✅ Verified all components working on M4 MPS

---

## 🏗️ Project Structure

```
chatbot-nlu-cornell/
├── config.yaml                      # Project configuration
├── requirements.txt                 # Dependencies
├── requirements-lock.txt            # Locked versions
│
├── src/
│   ├── __init__.py
│   ├── config.py                    # Config management
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py              # Corpus downloader (AUTO-FIND version)
│   │   ├── preprocessing.py         # Text processing & vocabulary
│   │   └── dataset.py               # PyTorch Dataset/DataLoader
│   └── utils/
│       ├── __init__.py
│       ├── device.py                # Device detection (MPS/CUDA/CPU)
│       ├── logging.py               # Custom logging (setup_logger)
│       ├── reproducibility.py       # Seed management
│       └── experiment_tracking.py   # W&B integration
│
├── scripts/
│   └── prepare_data.py              # Main pipeline script
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py        # Unit tests
│   └── test_dataset.py              # Unit tests
│
├── data/
│   ├── raw/
│   │   └── cornell_movie_dialogs/
│   │       └── cornell movie-dialogs corpus/  # NOTE: Has spaces!
│   │           ├── movie_lines.txt (33 MB)
│   │           ├── movie_conversations.txt (6.4 MB)
│   │           ├── movie_characters_metadata.txt
│   │           └── movie_titles_metadata.txt
│   └── processed/
│       └── vocab.pkl                # Saved vocabulary
│
├── checkpoints/                     # Model checkpoints (Phase 2)
├── experiments/                     # Experiment logs (Phase 2)
└── notebooks/                       # Analysis notebooks (optional)
```

---

## 📊 Data Statistics

### Corpus
- **Total lines:** 304,446
- **Total conversations:** 83,097
- **Raw pairs:** 221,282
- **Filtered pairs:** 122,060 (55.2% kept)
- **Filtering criteria:** 3-20 tokens per sequence

### Vocabulary
- **Size:** 10,004 words (10,000 + 4 special tokens)
- **Special tokens:** `<PAD>`, `<SOS>`, `<EOS>`, `<UNK>`
- **Token occurrences:** 2,203,604
- **Unique words in corpus:** 16,675
- **Coverage:** ~60% of unique words

### Data Splits
- **Train:** 97,648 pairs (80%)
- **Validation:** 12,206 pairs (10%)
- **Test:** 12,206 pairs (10%)
- **Batch size:** 64
- **Train batches:** 1,526
- **Val batches:** 191
- **Test batches:** 191

---

## 🔧 Technical Configuration

### Environment
```yaml
Python: 3.13
PyTorch: 2.9.0
Device: Apple M4 (MPS)
Virtual Environment: venv
Seed: 42 (reproducible)
```

### Dependencies (Key)
```
torch==2.9.0
nltk==3.9.1
pyyaml
numpy
pandas
wandb
pytest
```

### Config Structure (config.yaml)
```yaml
project:
  name: "chatbot-nlu-cornell"
  seed: 42
  version: "0.1.0"

data:
  raw_data_path: "data/raw/cornell_movie_dialogs"
  processed_path: "data/processed"
  corpus_url: "https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip"
  
  # Preprocessing
  vocab_size: 10000
  max_length: 20
  min_length: 3
  min_word_freq: 3
  
  # Data splits
  train_split: 0.8
  val_split: 0.1
  test_split: 0.1
  
  # DataLoader
  batch_size: 64
  num_workers: 0
  shuffle_train: true
  pin_memory: false
  
  # Special tokens
  pad_token: "<PAD>"
  sos_token: "<SOS>"
  eos_token: "<EOS>"
  unk_token: "<UNK>"

model:
  embedding_dim: 256
  hidden_dim: 512
  num_layers: 2
  dropout: 0.1
  bidirectional: false

training:
  batch_size: 64
  num_epochs: 10
  learning_rate: 0.001
  gradient_clip: 1.0
  teacher_forcing_ratio: 0.5
  optimizer: "adam"
  weight_decay: 0.0001
  
device:
  force: null  # Auto-detect

wandb:
  enabled: true
  project_name: "chatbot-nlu-cornell"
```

---

## 🎯 Key Design Decisions

### 1. Logging Strategy
**Issue:** Custom `logging.py` module conflicts with standard library  
**Solution:** Use standard library logging with `import logging` directly in data pipeline  
**Note:** Custom logging module (`src.utils.logging`) available for training (Phase 2)

### 2. Config Loading
**Pattern:** Always use `Config.from_yaml()` or `load_config()`  
```python
from src.config import load_config
config = load_config("config.yaml")
```

### 3. Path Handling
**Issue:** Cornell corpus extracted with spaces in directory name  
**Solution:** Auto-find version that searches recursively for files  
**Location:** `src/data/download.py` uses `_find_corpus_files()` method

### 4. NLTK Dependencies
**Required:** `punkt_tab` for Python 3.13  
**Setup:**
```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

### 5. Vocabulary Management
- **Frequency filtering:** Min count = 3
- **Size limit:** 10,000 words
- **Coverage strategy:** Most frequent words for better generalization
- **Special tokens:** Always indices 0-3 (PAD, SOS, EOS, UNK)

---

## 🧪 Testing & Verification

### Manual Tests Passed
```bash
# Test config loading
python -c "from src.config import load_config; cfg = load_config('config.yaml'); print('✅')"

# Test vocabulary
python -c "from src.data.preprocessing import Vocabulary; vocab = Vocabulary.load('data/processed/vocab.pkl'); print(f'✅ {len(vocab)} words')"

# Test download
python -m src.data.download

# Test preprocessing
python -m src.data.preprocessing

# Test dataset
python -m src.data.dataset

# Full pipeline
python scripts/prepare_data.py
```

### Sample Output Verified
```
Input:  "we don't mean to invade your privacy but... was he ill, was he sick?"
Output: "was he swallowed?"

Batch shape: [64, 21] (64 sequences, max length 21)
Padding working correctly
Vocabulary encoding/decoding verified
```

---

## ⚠️ Known Issues & Solutions

### Issue 1: Directory Name with Spaces
**Problem:** Corpus extracts to `cornell movie-dialogs corpus/` (with spaces)  
**Status:** ✅ RESOLVED  
**Solution:** Auto-find downloader searches recursively

### Issue 2: Logging Import Conflicts
**Problem:** `src.utils.logging` conflicts with standard `logging`  
**Status:** ✅ RESOLVED  
**Solution:** Data pipeline uses standard library logging only

### Issue 3: Config Method Signature
**Problem:** `Config()` expects dict, not filepath  
**Status:** ✅ RESOLVED  
**Solution:** Always use `Config.from_yaml()` or `load_config()`

### Issue 4: NLTK Data Missing
**Problem:** `punkt_tab` not downloaded for Python 3.13  
**Status:** ✅ RESOLVED  
**Solution:** Run `nltk.download('punkt_tab')`

---

## 🔑 Critical Code Patterns

### 1. Loading Configuration
```python
from src.config import load_config

# Correct
config = load_config("config.yaml")

# Also correct
from src.config import Config
config = Config.from_yaml("config.yaml")

# WRONG - will fail
config = Config("config.yaml")  # ❌
```

### 2. Loading Vocabulary
```python
from pathlib import Path
from src.data.preprocessing import Vocabulary

vocab_path = Path(config.data.processed_path) / "vocab.pkl"
vocab = Vocabulary.load(str(vocab_path))

print(f"Vocabulary size: {len(vocab)}")
print(f"PAD index: {vocab.pad_idx}")
```

### 3. Creating DataLoaders
```python
from src.data.dataset import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders(config, vocab)

# Iterate
for batch_idx, (inputs, input_lengths, outputs, output_lengths) in enumerate(train_loader):
    # inputs: [batch_size, max_seq_len]
    # input_lengths: [batch_size]
    # outputs: [batch_size, max_seq_len]
    # output_lengths: [batch_size]
    pass
```

### 4. Setting Reproducibility
```python
from src.utils.reproducibility import set_seed

set_seed(config.project.seed)  # Always call at start
```

### 5. Device Management
```python
from src.utils.device import get_device

device = get_device(config)  # Auto-detects MPS/CUDA/CPU
print(f"Using device: {device}")
```

---

## 📦 Files Ready for Phase 2

### Core Modules (All Working)
- ✅ `src/config.py` - Configuration management
- ✅ `src/data/download.py` - Corpus downloader
- ✅ `src/data/preprocessing.py` - Text processing
- ✅ `src/data/dataset.py` - PyTorch Dataset
- ✅ `src/utils/device.py` - Device detection
- ✅ `src/utils/reproducibility.py` - Seed management
- ✅ `src/utils/experiment_tracking.py` - W&B integration

### Data Files (Generated)
- ✅ `data/processed/vocab.pkl` - Vocabulary (10K words)
- ✅ `data/raw/cornell_movie_dialogs/` - Corpus files

### Configuration
- ✅ `config.yaml` - All settings configured

---

## 🚀 Ready for Phase 2

### What's Ready
1. ✅ Data pipeline fully functional
2. ✅ Vocabulary built and saved
3. ✅ DataLoaders working with MPS
4. ✅ Configuration system working
5. ✅ Utilities ready (device, seed, logging)
6. ✅ All tests passing

### What Phase 2 Needs
1. ⏳ Encoder module (LSTM/GRU)
2. ⏳ Decoder module (LSTM/GRU)
3. ⏳ Attention mechanism
4. ⏳ Seq2Seq wrapper
5. ⏳ Training loop
6. ⏳ Evaluation metrics
7. ⏳ Checkpointing system

### Interface Contracts for Phase 2

#### DataLoader Output Format
```python
# What Phase 2 will receive from DataLoaders
for inputs, input_lengths, outputs, output_lengths in train_loader:
    # inputs: torch.Tensor [batch_size, max_input_len]
    # input_lengths: torch.Tensor [batch_size]
    # outputs: torch.Tensor [batch_size, max_output_len]
    # output_lengths: torch.Tensor [batch_size]
    
    # All tensors are on CPU initially
    # Phase 2 will move to device (MPS)
```

#### Vocabulary Interface
```python
vocab = Vocabulary.load("data/processed/vocab.pkl")

# Available attributes
vocab.pad_idx      # 0
vocab.sos_idx      # 1
vocab.eos_idx      # 2
vocab.unk_idx      # 3
len(vocab)         # 10004

# Available methods
vocab.encode(tokens, add_sos=True, add_eos=True)  # List[str] -> List[int]
vocab.decode(indices, remove_special=True)         # List[int] -> List[str]
```

#### Config Access Pattern
```python
config = load_config("config.yaml")

# Data settings
config.data.vocab_size        # 10000
config.data.batch_size        # 64
config.data.processed_path    # "data/processed"

# Model settings
config.model.embedding_dim    # 256
config.model.hidden_dim       # 512
config.model.num_layers       # 2
config.model.dropout          # 0.1

# Training settings
config.training.learning_rate      # 0.001
config.training.num_epochs         # 10
config.training.teacher_forcing_ratio  # 0.5
```

---

## 📝 Git Status

### Current Branch
```bash
main
```

### Tags
```bash
v0.1-setup-complete  # Phase 0
v0.2-data-pipeline   # Phase 1
```

### Commit Message Format
```
Phase 1: Data pipeline complete and tested

✅ Components:
- Cornell Movie Dialogues Corpus downloader with auto-find
- Text preprocessing with NLTK tokenization
- Vocabulary management (10K words)
- PyTorch Dataset and DataLoader with padding
- Complete test suite

✅ Data Statistics:
- 304,446 movie lines
- 83,097 conversations
- 122,060 conversation pairs
- 10,004 vocabulary words
- Train/val/test: 97,648 / 12,206 / 12,206

✅ Verified working on:
- Apple M4 with MPS
- Python 3.13
- PyTorch 2.9.0
```

---

## 🎓 Lessons Learned

1. **Always check module naming conflicts** - Custom modules shouldn't shadow stdlib
2. **Use class methods for loading** - `Config.from_yaml()` pattern is clearer
3. **Handle filesystem variations** - Auto-find patterns more robust than hardcoded paths
4. **Test incrementally** - Module-by-module testing catches issues early
5. **Document interfaces** - Clear contracts between phases prevent integration issues

---

## 📞 Quick Reference Commands

```bash
# Activate environment
source venv/bin/activate

# Load config and test
python -c "from src.config import load_config; cfg = load_config('config.yaml'); print('✅')"

# Load vocabulary
python -c "from src.data.preprocessing import Vocabulary; vocab = Vocabulary.load('data/processed/vocab.pkl'); print(f'{len(vocab)} words')"

# Run full pipeline
python scripts/prepare_data.py

# Test DataLoader
python -m src.data.dataset

# Check git status
git status
git log --oneline --decorate

# Start Phase 2
# (Load this document in new chat)
```

---

## ✅ Phase 1 Sign-Off

**Status:** COMPLETE AND PRODUCTION-READY  
**Next Phase:** Phase 2 - Model Architecture  
**Estimated Time:** 5-6 hours  
**Prerequisites:** All met ✅

**Ready to proceed!** 🚀

---

*Document Version: 1.0*  
*Last Updated: November 6, 2025*  
*Author: AI Assistant + User*

