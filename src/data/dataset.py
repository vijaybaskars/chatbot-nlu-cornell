"""
PyTorch Dataset and DataLoader for conversation pairs
FIXED - Proper logging imports
"""
import random
from pathlib import Path
from typing import List, Tuple, Optional
import logging as log  # Use alias to avoid conflict

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from src.data.preprocessing import (
    load_cornell_data,
    create_conversation_pairs,
    filter_pairs,
    TextPreprocessor,
    Vocabulary
)

logger = log.getLogger(__name__)


class ConversationDataset(Dataset):
    """Dataset for conversation pairs"""
    
    def __init__(self, pairs: List[Tuple[List[str], List[str]]], 
                 vocab: Vocabulary):
        """
        Args:
            pairs: List of (input_tokens, output_tokens)
            vocab: Vocabulary instance
        """
        self.pairs = pairs
        self.vocab = vocab
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single conversation pair
        
        Returns:
            Tuple of (input_indices, output_indices) as tensors
        """
        input_tokens, output_tokens = self.pairs[idx]
        
        # Encode to indices
        input_indices = self.vocab.encode(input_tokens, add_sos=False, add_eos=True)
        output_indices = self.vocab.encode(output_tokens, add_sos=True, add_eos=True)
        
        return (torch.tensor(input_indices, dtype=torch.long),
                torch.tensor(output_indices, dtype=torch.long))


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]], 
               pad_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function for DataLoader - pads sequences in batch
    
    Args:
        batch: List of (input, output) tensor pairs
        pad_idx: Index of padding token
        
    Returns:
        Tuple of (input_padded, input_lengths, output_padded, output_lengths)
    """
    # Separate inputs and outputs
    inputs, outputs = zip(*batch)
    
    # Get lengths before padding
    input_lengths = torch.tensor([len(seq) for seq in inputs], dtype=torch.long)
    output_lengths = torch.tensor([len(seq) for seq in outputs], dtype=torch.long)
    
    # Pad sequences
    input_padded = pad_sequence(inputs, batch_first=True, padding_value=pad_idx)
    output_padded = pad_sequence(outputs, batch_first=True, padding_value=pad_idx)
    
    return input_padded, input_lengths, output_padded, output_lengths


def create_dataloaders(config, vocab: Vocabulary) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders
    
    Args:
        config: Configuration object
        vocab: Vocabulary instance
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from src.data.download import CornellCorpusDownloader
    
    # Get file paths
    downloader = CornellCorpusDownloader(
        config.data.corpus_url,
        config.data.raw_data_path
    )
    file_paths = downloader.get_file_paths()
    
    # Load and preprocess data
    logger.info("Loading Cornell corpus...")
    lines, conversations = load_cornell_data(file_paths)
    
    preprocessor = TextPreprocessor(lowercase=True)
    
    logger.info("Creating conversation pairs...")
    pairs = create_conversation_pairs(lines, conversations, preprocessor)
    
    logger.info("Filtering pairs by length...")
    pairs = filter_pairs(
        pairs,
        min_length=config.data.min_length,
        max_length=config.data.max_length
    )
    
    # Shuffle pairs
    random.shuffle(pairs)
    
    # Split data
    n_total = len(pairs)
    n_train = int(n_total * config.data.train_split)
    n_val = int(n_total * config.data.val_split)
    
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:n_train + n_val]
    test_pairs = pairs[n_train + n_val:]
    
    logger.info(f"Data split:")
    logger.info(f"  Train: {len(train_pairs)} pairs ({config.data.train_split*100:.0f}%)")
    logger.info(f"  Val: {len(val_pairs)} pairs ({config.data.val_split*100:.0f}%)")
    logger.info(f"  Test: {len(test_pairs)} pairs ({config.data.test_split*100:.0f}%)")
    
    # Create datasets
    train_dataset = ConversationDataset(train_pairs, vocab)
    val_dataset = ConversationDataset(val_pairs, vocab)
    test_dataset = ConversationDataset(test_pairs, vocab)
    
    # Create collate function with vocab's pad_idx
    collate = lambda batch: collate_fn(batch, vocab.pad_idx)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=config.data.shuffle_train,
        num_workers=config.data.num_workers,
        collate_fn=collate,
        pin_memory=config.data.pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        collate_fn=collate,
        pin_memory=config.data.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        collate_fn=collate,
        pin_memory=config.data.pin_memory
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test dataset and dataloader
    from src.config import load_config
    from src.utils import logging as custom_logging
    from src.utils.reproducibility import set_seed
    
    custom_logging.setup_logging()
    config = load_config("config.yaml")
    
    # Use project seed
    set_seed(config.project.seed)
    
    # Load vocabulary
    vocab_path = Path(config.data.processed_path) / "vocab.pkl"
    
    if not vocab_path.exists():
        print("❌ Vocabulary not found. Run preprocessing.py first!")
        exit(1)
    
    vocab = Vocabulary.load(str(vocab_path))
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(config, vocab)
    
    # Test batch
    print("\nTesting batch retrieval...")
    for batch_idx, (inputs, input_lengths, outputs, output_lengths) in enumerate(train_loader):
        print(f"\nBatch {batch_idx + 1}:")
        print(f"  Input shape: {inputs.shape}")
        print(f"  Input lengths: {input_lengths[:5].tolist()}")
        print(f"  Output shape: {outputs.shape}")
        print(f"  Output lengths: {output_lengths[:5].tolist()}")
        
        # Decode first example
        print(f"\n  First example:")
        input_tokens = vocab.decode(inputs[0].tolist())
        output_tokens = vocab.decode(outputs[0].tolist())
        print(f"    Input: {' '.join(input_tokens)}")
        print(f"    Output: {' '.join(output_tokens)}")
        
        if batch_idx >= 2:  # Show 3 batches
            break
    
    print(f"\n✅ Dataset and DataLoader working correctly!")
