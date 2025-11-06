"""
Main script to prepare data pipeline
FIXED - Handles setup_logging signature correctly
"""
import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging as log

from src.config import load_config
from src.utils.reproducibility import set_seed
from src.data.download import download_cornell_corpus
from src.data.preprocessing import (
    load_cornell_data,
    create_conversation_pairs,
    filter_pairs,
    TextPreprocessor,
    Vocabulary
)
from src.data.dataset import create_dataloaders

# Set up basic logging
log.basicConfig(
    level=log.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = log.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare Cornell corpus data pipeline")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--download-only", action="store_true",
                       help="Only download data, don't process")
    args = parser.parse_args()
    
    # Load config and set seed
    config = load_config(args.config)
    set_seed(config.project.seed)
    
    logger.info("=" * 60)
    logger.info("Cornell Movie Dialogues - Data Pipeline")
    logger.info("=" * 60)
    
    # Step 1: Download corpus
    logger.info("\n[Step 1/5] Downloading Cornell corpus...")
    success = download_cornell_corpus(config)
    
    if not success:
        logger.error("Download failed!")
        return
    
    if args.download_only:
        logger.info("Download complete! (--download-only flag set)")
        return
    
    # Step 2: Load data
    logger.info("\n[Step 2/5] Loading corpus data...")
    from src.data.download import CornellCorpusDownloader
    downloader = CornellCorpusDownloader(
        config.data.corpus_url,
        config.data.raw_data_path
    )
    file_paths = downloader.get_file_paths()
    lines, conversations = load_cornell_data(file_paths)
    
    # Step 3: Create conversation pairs
    logger.info("\n[Step 3/5] Creating conversation pairs...")
    preprocessor = TextPreprocessor(lowercase=True)
    pairs = create_conversation_pairs(lines, conversations, preprocessor)
    
    # Filter by length
    logger.info("\n[Step 4/5] Filtering pairs...")
    pairs = filter_pairs(
        pairs,
        min_length=config.data.min_length,
        max_length=config.data.max_length
    )
    
    # Step 5: Build vocabulary
    logger.info("\n[Step 5/5] Building vocabulary...")
    all_sentences = []
    for input_tokens, output_tokens in pairs:
        all_sentences.append(input_tokens)
        all_sentences.append(output_tokens)
    
    vocab = Vocabulary(
        pad_token=config.data.pad_token,
        sos_token=config.data.sos_token,
        eos_token=config.data.eos_token,
        unk_token=config.data.unk_token
    )
    
    vocab.build_from_sentences(
        all_sentences,
        max_size=config.data.vocab_size,
        min_freq=config.data.min_word_freq
    )
    
    # Save vocabulary
    vocab_path = Path(config.data.processed_path) / "vocab.pkl"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab.save(str(vocab_path))
    
    # Test DataLoader creation
    logger.info("\nTesting DataLoader creation...")
    train_loader, val_loader, test_loader = create_dataloaders(config, vocab)
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("✅ Data Pipeline Complete!")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  - Seed: {config.project.seed}")
    logger.info(f"  - Vocab size: {config.data.vocab_size}")
    logger.info(f"  - Max length: {config.data.max_length}")
    logger.info(f"  - Min length: {config.data.min_length}")
    logger.info(f"  - Batch size: {config.data.batch_size}")
    logger.info(f"\nData Statistics:")
    logger.info(f"  - Total pairs: {len(pairs):,}")
    logger.info(f"  - Train batches: {len(train_loader)}")
    logger.info(f"  - Val batches: {len(val_loader)}")
    logger.info(f"  - Test batches: {len(test_loader)}")
    logger.info(f"\nVocabulary:")
    logger.info(f"  - Size: {len(vocab)} words")
    logger.info(f"  - Saved to: {vocab_path}")
    logger.info(f"\nData Splits:")
    logger.info(f"  - Train: {config.data.train_split*100:.0f}% = {len(train_loader.dataset):,} pairs")
    logger.info(f"  - Val: {config.data.val_split*100:.0f}% = {len(val_loader.dataset):,} pairs")
    logger.info(f"  - Test: {config.data.test_split*100:.0f}% = {len(test_loader.dataset):,} pairs")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
