"""
Data download module for Cornell Movie Dialogues Corpus
FIXED - Better path handling for extraction
"""
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CornellCorpusDownloader:
    """Download and extract Cornell Movie Dialogues Corpus"""
    
    def __init__(self, url: str, data_dir: str):
        """
        Args:
            url: URL to download corpus from
            data_dir: Directory to save the corpus
        """
        self.url = url
        self.data_dir = Path(data_dir)
        self.zip_path = self.data_dir / "cornell_movie_dialogs_corpus.zip"
        
    def download(self, force: bool = False) -> bool:
        """
        Download the corpus if not already present
        
        Args:
            force: If True, re-download even if file exists
            
        Returns:
            True if download successful or file exists
        """
        # Create directory if it doesn't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if already downloaded
        if self.zip_path.exists() and not force:
            logger.info(f"Corpus already downloaded at {self.zip_path}")
            return True
        
        try:
            logger.info(f"Downloading Cornell corpus from {self.url}")
            
            # Download with progress
            def report_progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                percent = min(downloaded / total_size * 100, 100)
                print(f"\rDownload progress: {percent:.1f}%", end="")
            
            urllib.request.urlretrieve(
                self.url, 
                self.zip_path, 
                reporthook=report_progress
            )
            print()  # New line after progress
            
            logger.info(f"Download complete: {self.zip_path}")
            return True
            
        except Exception as e:
            logger.error(f"Download failed: {e}")
            if self.zip_path.exists():
                self.zip_path.unlink()  # Remove partial download
            return False
    
    def extract(self, force: bool = False) -> bool:
        """
        Extract the downloaded zip file
        
        Args:
            force: If True, re-extract even if already extracted
            
        Returns:
            True if extraction successful
        """
        if not self.zip_path.exists():
            logger.error(f"Zip file not found: {self.zip_path}")
            return False
        
        # Check if files already extracted
        file_paths = self._find_corpus_files()
        if file_paths and not force:
            logger.info(f"Corpus already extracted")
            return True
        
        try:
            logger.info(f"Extracting {self.zip_path}")
            
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            
            logger.info(f"Extraction complete")
            return True
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return False
    
    def _find_corpus_files(self) -> Optional[dict]:
        """
        Find corpus files in the data directory
        
        Returns:
            Dictionary with paths to corpus files, or None if not found
        """
        # Search for the files recursively
        search_patterns = {
            "movie_lines": "movie_lines.txt",
            "movie_conversations": "movie_conversations.txt",
            "movie_characters": "movie_characters_metadata.txt",
            "movie_titles": "movie_titles_metadata.txt"
        }
        
        file_paths = {}
        
        # Search recursively in data_dir
        for key, filename in search_patterns.items():
            found_files = list(self.data_dir.rglob(filename))
            if found_files:
                file_paths[key] = found_files[0]  # Take first match
        
        # Return None if not all files found
        if len(file_paths) != len(search_patterns):
            return None
        
        return file_paths
    
    def get_file_paths(self) -> dict:
        """
        Get paths to the corpus files
        
        Returns:
            Dictionary with paths to main corpus files
        """
        # Try to find files first
        file_paths = self._find_corpus_files()
        
        if file_paths:
            return file_paths
        
        # Fallback to expected location
        base_dir = self.data_dir / "cornell_movie_dialogs_corpus"
        
        return {
            "movie_lines": base_dir / "movie_lines.txt",
            "movie_conversations": base_dir / "movie_conversations.txt",
            "movie_characters": base_dir / "movie_characters_metadata.txt",
            "movie_titles": base_dir / "movie_titles_metadata.txt"
        }
    
    def verify_download(self) -> bool:
        """
        Verify all required files are present
        
        Returns:
            True if all files exist
        """
        file_paths = self.get_file_paths()
        
        all_exist = all(path.exists() for path in file_paths.values())
        
        if all_exist:
            logger.info("✅ All corpus files verified")
            for name, path in file_paths.items():
                size = path.stat().st_size / (1024 * 1024)  # MB
                logger.info(f"  - {name}: {size:.2f} MB")
        else:
            logger.error("❌ Some corpus files missing")
            for name, path in file_paths.items():
                status = "✅" if path.exists() else "❌"
                logger.info(f"  {status} {name}: {path}")
                
            # Try to diagnose
            logger.info("\nSearching for files in data directory...")
            txt_files = list(self.data_dir.rglob("*.txt"))
            if txt_files:
                logger.info(f"Found {len(txt_files)} .txt files:")
                for f in txt_files:
                    logger.info(f"  - {f.relative_to(self.data_dir)}")
            else:
                logger.info("No .txt files found in data directory")
        
        return all_exist


def download_cornell_corpus(config) -> bool:
    """
    Convenience function to download Cornell corpus
    
    Args:
        config: Configuration object
        
    Returns:
        True if successful
    """
    downloader = CornellCorpusDownloader(
        url=config.data.corpus_url,
        data_dir=config.data.raw_data_path
    )
    
    # Download and extract
    if not downloader.download():
        return False
    
    if not downloader.extract():
        return False
    
    # Verify
    return downloader.verify_download()


if __name__ == "__main__":
    # Test the downloader
    from src.config import load_config
    
    config = load_config("config.yaml")
    
    success = download_cornell_corpus(config)
    
    if success:
        print("\n✅ Cornell corpus ready!")
    else:
        print("\n❌ Download failed")
