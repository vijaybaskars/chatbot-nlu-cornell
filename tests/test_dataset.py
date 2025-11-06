"""
Unit tests for dataset module
"""
import unittest
import torch

from src.data.preprocessing import Vocabulary
from src.data.dataset import ConversationDataset, collate_fn


class TestConversationDataset(unittest.TestCase):
    """Test ConversationDataset class"""
    
    def setUp(self):
        self.vocab = Vocabulary()
        sentences = [["hello", "world"], ["how", "are", "you"]]
        self.vocab.build_from_sentences(sentences)
        
        self.pairs = [
            (["hello"], ["world"]),
            (["how", "are"], ["you"])
        ]
        
        self.dataset = ConversationDataset(self.pairs, self.vocab)
    
    def test_length(self):
        self.assertEqual(len(self.dataset), 2)
    
    def test_getitem(self):
        input_tensor, output_tensor = self.dataset[0]
        self.assertIsInstance(input_tensor, torch.Tensor)
        self.assertIsInstance(output_tensor, torch.Tensor)
        self.assertEqual(input_tensor.dtype, torch.long)
        self.assertEqual(output_tensor.dtype, torch.long)
    
    def test_encoding(self):
        input_tensor, output_tensor = self.dataset[0]
        # Input should have EOS token
        self.assertEqual(input_tensor[-1].item(), self.vocab.eos_idx)
        # Output should have SOS and EOS tokens
        self.assertEqual(output_tensor[0].item(), self.vocab.sos_idx)
        self.assertEqual(output_tensor[-1].item(), self.vocab.eos_idx)


class TestCollateFn(unittest.TestCase):
    """Test collate function"""
    
    def test_collate(self):
        # Create sample batch
        batch = [
            (torch.tensor([1, 2, 3]), torch.tensor([4, 5])),
            (torch.tensor([6, 7]), torch.tensor([8, 9, 10]))
        ]
        
        input_padded, input_lengths, output_padded, output_lengths = collate_fn(batch, pad_idx=0)
        
        # Check shapes
        self.assertEqual(input_padded.shape[0], 2)  # Batch size
        self.assertEqual(output_padded.shape[0], 2)
        
        # Check lengths
        self.assertEqual(input_lengths[0].item(), 3)
        self.assertEqual(input_lengths[1].item(), 2)
        self.assertEqual(output_lengths[0].item(), 2)
        self.assertEqual(output_lengths[1].item(), 3)
        
        # Check padding
        self.assertEqual(input_padded.shape[1], 3)  # Max length in batch
        self.assertEqual(output_padded.shape[1], 3)
    
    def test_collate_padding_value(self):
        batch = [
            (torch.tensor([1, 2]), torch.tensor([3, 4, 5])),
            (torch.tensor([6, 7, 8]), torch.tensor([9]))
        ]
        
        pad_idx = 99
        input_padded, _, output_padded, _ = collate_fn(batch, pad_idx=pad_idx)
        
        # Check that padding uses correct value
        self.assertEqual(input_padded[0, 2].item(), pad_idx)
        self.assertEqual(output_padded[1, 1].item(), pad_idx)


if __name__ == "__main__":
    unittest.main()
