# Chatbot with Natural Language Understanding - Cornell Movie Dialogues

A deep learning project implementing LSTM-based Seq2Seq model with Bahdanau attention mechanism for conversational AI, trained on the Cornell Movie Dialogues Corpus.

**Team**: Vijaybaskar Santhapillai, Goutam Bhattacharya, Abhirup Ghosh
**Course**: Deep Learning (MTech)
**Date**: November 2025

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Dataset Setup](#-dataset-setup)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Results](#-results)
- [Documentation](#-documentation)

---

## 🎯 Project Overview

This project implements a conversational chatbot using sequence-to-sequence (Seq2Seq) LSTM architecture with Bahdanau attention mechanism. The model is trained on the Cornell Movie Dialogues Corpus and optimized to run on consumer hardware (MacBook Pro M4 with Apple Silicon).

**Key Achievements**:
-  Validation perplexity: **132.94** (60% improvement from baseline)
-  Model size: **19.2M parameters** (75% reduction from initial 76M)
-  Training time: **3-4 hours** on MacBook Pro M4
-  Inference latency: **20-50ms** (real-time conversation)
-  Quality improvements: **~110%** boost through inference optimization

---

## ✨ Features

### Core Features
- **LSTM-based Seq2Seq**: Encoder-decoder architecture for dialogue generation
- **Bahdanau Attention**: Context-aware response generation
- **Temperature Sampling**: Balanced coherence and diversity (T=0.7)
- **Quality Filtering**: Post-processing with 7 filtering rules + intelligent fallbacks
- **Repetition Penalty**: Reduces repetitive token patterns
- **Minimum Length Enforcement**: Prevents ultra-short incomplete responses

### Training Features
- **Advanced Callbacks**: Auto-checkpointing, metrics tracking, model evaluation
- **Early Stopping**: Prevents overfitting (patience: 7 epochs)
- **Learning Rate Scheduling**: ReduceLROnPlateau (patience: 3 epochs)
- **MPS Acceleration**: Optimized for Apple Silicon (M1/M2/M3/M4)

### Deployment
- **CLI Chat Interface**: Interactive command-line chatbot
- **Real-time Inference**: 20-50ms response time
- **Comprehensive Testing**: 38/38 unit tests passing

---

## 🏗️ Architecture

```
Input Sequence
     ↓
[Embedding Layer (128-dim)]
     ↓
[LSTM Encoder (256 hidden units, 1 layer)]
     ↓
[Bahdanau Attention Mechanism]
     ↓
[LSTM Decoder (256 hidden units, 1 layer)]
     ↓
[Softmax + Temperature Sampling (T=0.7)]
     ↓
[Quality Filter + Repetition Penalty]
     ↓
Output Response
```

**Model Configuration**:
- Embedding dimension: 128
- Hidden dimension: 256
- Number of layers: 1
- Dropout: 0.3
- Vocabulary size: 5,000 tokens
- Max sequence length: 20 tokens
- Total parameters: 19.2M

---

## 🔧 Installation

### Prerequisites
- Python 3.13+ (tested on Python 3.13)
- macOS with Apple Silicon (M1/M2/M3/M4) or any system with PyTorch support
- 8GB+ RAM recommended
- 2GB+ free disk space (excluding checkpoints)

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/chatbot-nlu-cornell.git
cd chatbot-nlu-cornell
```

### Step 2: Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Key Dependencies**:
- `torch==2.5.1` - PyTorch deep learning framework
- `numpy==2.2.0` - Numerical computations
- `tqdm==4.67.1` - Progress bars
- `pyyaml==6.0.2` - Configuration file parsing
- `requests==2.32.3` - HTTP library for dataset download
- `pytest==8.3.3` - Testing framework

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS Available: {torch.backends.mps.is_available()}')"
```

Expected output:
```
PyTorch: 2.5.1
MPS Available: True  # On Apple Silicon
```

---

## 📦 Dataset Setup

### Automatic Download and Processing

The Cornell Movie Dialogues Corpus will be **automatically downloaded and processed** when you run training for the first time. No manual download required!

```bash
# This will automatically download and preprocess the dataset
python scripts/train.py
```

### Manual Dataset Setup 

If you want to manually download and preprocess the dataset:

#### Step 1: Download Dataset

```bash
# The dataset will be downloaded to data/raw/
# URL: https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip
python scripts/download_data.py
```

#### Step 2: Preprocess Dataset

```bash
# This creates vocabulary and processes dialogues
python scripts/preprocess.py
```

**Preprocessing Details**:
- Extracts conversation pairs from movie dialogues
- Creates vocabulary from top 5,000 frequent words
- Filters sequences: min length 2, max length 20 tokens
- Splits data: 80% train, 10% validation, 10% test
- Generates ~61,000 conversation pairs

**Output Files** (created in `data/processed/`):
- `vocab.pkl` - Vocabulary object (5,000 tokens)
- `train.pkl` - Training pairs (~48,800 pairs)
- `val.pkl` - Validation pairs (~6,100 pairs)
- `test.pkl` - Test pairs (~6,100 pairs)

### Dataset Statistics

| Metric | Value |
|--------|-------|
| Total lines | 304,713 |
| Total conversations | ~220,000 |
| Training pairs | ~61,000 |
| Vocabulary size | 5,000 tokens |
| Vocabulary coverage | ~95% of corpus |
| Train/Val/Test split | 80/10/10 |

---

## 🚀 Usage

### Training the Model

Train the Seq2Seq model from scratch:

```bash
# Train with default configuration
python scripts/train.py

# Train with custom config
python scripts/train.py --config config.yaml
```

**Training Configuration** (`config.yaml`):
- Batch size: 64
- Learning rate: 0.001
- Epochs: 15
- Optimizer: Adam
- Teacher forcing ratio: 0.95
- Gradient clipping: 1.0

**Expected Training Time**:
- MacBook Pro M4: ~3-4 hours
- GPU (CUDA): ~1-2 hours
- CPU: ~8-12 hours

**Output**:
- Checkpoints saved in `checkpoints/`
- Best model: `checkpoints/best_model.pt`
- Training visualizations: `visualizations/training/`

### Running the Chatbot

Start an interactive chat session:

```bash
# Standard chat interface
python scripts/chat.py
```

**Example Conversation**:
```
Loading model...
Using Apple Silicon (MPS)

============================================================
CHATBOT CLI (PPL: 132.94)
============================================================
Using optimized sampling (T=0.7, min_length=3, max_length=20)
Type 'quit' to exit
============================================================

You: hi
Bot: how are you ?

You: i am doing good
Bot: for you ?

You: where are you from?
Bot: im from the city .

You: quit
Goodbye!
```

### Running Tests

Execute the test suite:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_data.py

# Run with verbose output
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src
```

**Test Coverage**:
- Data preprocessing: `tests/test_data.py`
- Model architecture: `tests/test_models.py`
- Training pipeline: `tests/test_training.py`
- Total tests: 38/38 passing 

### Evaluating the Model

Evaluate model performance on test set:

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

---

## 📁 Project Structure

```
chatbot-nlu-cornell/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── config.yaml                        # Model and training configuration
├── .gitignore                         # Git ignore rules
│
├── data/                              # Dataset directory (gitignored)
│   ├── raw/                          # Raw Cornell Movie Dialogues
│   ├── processed/                    # Preprocessed data (vocab, train, val, test)
│   └── splits/                       # Data split information
│
├── src/                              # Source code
│   ├── __init__.py
│   ├── config.py                     # Configuration loader
│   ├── data/                         # Data processing
│   │   ├── __init__.py
│   │   ├── preprocessing.py          # Vocabulary and text processing
│   │   ├── dataset.py                # PyTorch Dataset class
│   │   └── dataloader.py             # DataLoader creation
│   ├── models/                       # Model architectures
│   │   ├── __init__.py
│   │   ├── encoder.py                # LSTM Encoder
│   │   ├── decoder.py                # LSTM Decoder
│   │   ├── attention.py              # Bahdanau Attention
│   │   └── seq2seq.py                # Seq2Seq wrapper
│   ├── training/                     # Training utilities
│   │   ├── __init__.py
│   │   ├── trainer.py                # Training loop
│   │   ├── metrics.py                # Loss, perplexity, accuracy
│   │   ├── callbacks.py              # Checkpointing, early stopping
│   │   └── evaluator.py              # Model evaluation
│   ├── inference/                    # Inference utilities
│   │   ├── __init__.py
│   │   ├── beam_search.py            # Beam search decoding
│   │   └── quality_filter.py         # Response quality filtering
│   └── utils/                        # Utility functions
│       ├── __init__.py
│       └── device.py                 # Device detection (CPU/CUDA/MPS)
│
├── scripts/                          # Executable scripts
│   ├── download_data.py              # Download Cornell dataset
│   ├── preprocess.py                 # Preprocess dataset
│   ├── train.py                      # Train model
│   ├── evaluate.py                   # Evaluate on test set
│   ├── chat.py                       # Interactive chatbot (optimized)
│   └── chat_cli_sampling.py          # Interactive chatbot (sampling mode)
│
├── tests/                            # Unit tests (38 tests)
│   ├── __init__.py
│   ├── test_data.py                  # Data preprocessing tests
│   ├── test_models.py                # Model architecture tests
│   └── test_training.py              # Training pipeline tests
│
├── checkpoints/                      # Model checkpoints (gitignored)
│   └── best_model.pt                 # Best trained model (~45MB)
│
├── visualizations/                   # Training visualizations
│   └── training/
│       ├── loss_curves.png           # Training/validation loss
│       ├── perplexity.png            # Validation perplexity
│       └── training_report.txt       # Training summary
│
```

### Key Files Description

#### Configuration
- **`config.yaml`**: Central configuration for model architecture, training hyperparameters, and data processing settings

#### Source Code (`src/`)
- **`src/data/preprocessing.py`**: `Vocabulary` class for tokenization, encoding/decoding
- **`src/models/encoder.py`**: LSTM encoder that processes input sequences
- **`src/models/decoder.py`**: LSTM decoder that generates responses
- **`src/models/attention.py`**: Bahdanau attention mechanism
- **`src/models/seq2seq.py`**: Complete Seq2Seq model wrapper
- **`src/training/trainer.py`**: Main training loop with callbacks
- **`src/training/callbacks.py`**: Checkpointing, early stopping, LR scheduling
- **`src/inference/quality_filter.py`**: Post-processing quality filter with 7 rules

#### Scripts (`scripts/`)
- **`scripts/train.py`**: Main training script with progress tracking
- **`scripts/chat.py`**: Interactive chatbot with all optimizations (recommended)
- **`scripts/evaluate.py`**: Model evaluation on test set

---

## 📊 Results

### Training Performance

| Metric | Initial Model | Final Model | Improvement |
|--------|--------------|-------------|-------------|
| Model Size | 76M params | 19.2M params | 75% reduction |
| Validation Perplexity | 380+ | 132.94 | 60% improvement |
| Training Time | N/A (overfitted) | 3-4 hours | Converged |
| Train-Val Gap | Massive | Minimal | Good generalization |

### Inference Optimization Results

| Improvement | Change | Impact |
|-------------|--------|--------|
| Longer Responses | max_length: 10 → 20 | Complete sentences |
| Quality Filtering | 7 rules + fallbacks | Filters broken outputs |
| Minimum Length | min_length = 3 | Prevents ultra-short |
| Repetition Penalty | Factor: 1.2, Window: 10 | Reduces repetition |
| Temperature Tuning | T = 0.7 | Balanced coherence |

---

## 📞 Contact

For questions or collaboration:
- **Email**: vijaybaskars@gmail.com
- **GitHub**: [vijaybaskars](https://github.com/vijaybaskars)

---


