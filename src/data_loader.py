# Data loading utilities for fake news detection

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
import pandas as pd
from sklearn.model_selection import train_test_split
import os
from .config import BATCH_SIZE, MAX_LENGTH, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, RANDOM_SEED, MODEL_NAME, DEVICE, PROCESSED_DATA_DIR
from .utils import clean_text

class FakeNewsDataset(Dataset):
    """Custom Dataset class for fake news data."""
    
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        """
        Initialize dataset.
        
        Args:
            texts: List of text strings
            labels: List of labels (0 for Real, 1 for Fake)
            tokenizer: BERT tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        """Get a single sample."""
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(label, dtype=torch.long)
        }

def load_and_preprocess_data(csv_path, text_column='text', label_column='label'):
    """
    Load and preprocess data from CSV.
    
    Args:
        csv_path: Path to CSV file
        text_column: Name of text column
        label_column: Name of label column
        
    Returns:
        Cleaned texts and labels
    """
    df = pd.read_csv(csv_path)
    
    # Clean text
    texts = df[text_column].apply(clean_text).tolist()
    labels = df[label_column].tolist()
    
    # Remove empty texts
    valid_indices = [i for i, text in enumerate(texts) if len(text) > 0]
    texts = [texts[i] for i in valid_indices]
    labels = [labels[i] for i in valid_indices]
    
    return texts, labels

def create_data_loaders(train_texts, train_labels, val_texts, val_labels, 
                       test_texts, test_labels, batch_size=BATCH_SIZE):
    """
    Create DataLoaders for training, validation, and testing.
    
    Args:
        train_texts, val_texts, test_texts: Lists of texts
        train_labels, val_labels, test_labels: Lists of labels
        batch_size: Batch size
        
    Returns:
        Dictionary with train, val, and test DataLoaders
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Create datasets
    train_dataset = FakeNewsDataset(train_texts, train_labels, tokenizer)
    val_dataset = FakeNewsDataset(val_texts, val_labels, tokenizer)
    test_dataset = FakeNewsDataset(test_texts, test_labels, tokenizer)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }, tokenizer

def split_data(texts, labels, train_size=TRAIN_SIZE, val_size=VAL_SIZE, 
               test_size=TEST_SIZE, random_state=RANDOM_SEED):
    """
    Split data into train, validation, and test sets.
    
    Args:
        texts: List of texts
        labels: List of labels
        train_size: Proportion for training
        val_size: Proportion for validation
        test_size: Proportion for testing
        random_state: Random seed
        
    Returns:
        Tuple of (train_texts, train_labels, val_texts, val_labels, 
                  test_texts, test_labels)
    """
    # First split: train+val vs test
    train_val_texts, test_texts, train_val_labels, test_labels = train_test_split(
        texts, labels, 
        test_size=test_size, 
        random_state=random_state,
        stratify=labels
    )
    
    # Second split: train vs val
    val_proportion = val_size / (1 - test_size)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_val_texts, train_val_labels,
        test_size=val_proportion,
        random_state=random_state,
        stratify=train_val_labels
    )
    
    print(f"\nData Split Summary:")
    print(f"Training set: {len(train_texts)} samples")
    print(f"Validation set: {len(val_texts)} samples")
    print(f"Test set: {len(test_texts)} samples")
    print(f"Total: {len(texts)} samples")
    
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels

def prepare_sample_data(true_csv_path, fake_csv_path):
    """
    Prepare sample data from separate true and fake CSV files.
    (Common for Kaggle Fake and Real News Dataset)
    
    Args:
        true_csv_path: Path to CSV with real news
        fake_csv_path: Path to CSV with fake news
        
    Returns:
        Combined texts and labels
    """
    # Load real news
    true_df = pd.read_csv(true_csv_path)
    fake_df = pd.read_csv(fake_csv_path)
    
    # Extract text (adjust column names as needed)
    true_texts = true_df['text'].apply(clean_text).tolist() if 'text' in true_df.columns else true_df['article'].apply(clean_text).tolist()
    fake_texts = fake_df['text'].apply(clean_text).tolist() if 'text' in fake_df.columns else fake_df['article'].apply(clean_text).tolist()
    
    # Create labels (0 for Real, 1 for Fake)
    true_labels = [0] * len(true_texts)
    fake_labels = [1] * len(fake_texts)
    
    # Combine
    all_texts = true_texts + fake_texts
    all_labels = true_labels + fake_labels
    
    # Remove empty texts
    valid_indices = [i for i, text in enumerate(all_texts) if len(text) > 50]
    all_texts = [all_texts[i] for i in valid_indices]
    all_labels = [all_labels[i] for i in valid_indices]
    
    # For better accuracy, use more training data
    sample_size = min(10000, len(all_texts))  # Use up to 10000 samples for better accuracy
    import random
    random.seed(RANDOM_SEED)
    sample_indices = random.sample(range(len(all_texts)), sample_size)
    all_texts = [all_texts[i] for i in sample_indices]
    all_labels = [all_labels[i] for i in sample_indices]
    
    print(f"Loaded {len(true_texts)} real news and {len(fake_texts)} fake news articles")
    print(f"Using sample of {sample_size} valid samples for faster training")
    print(f"Total valid samples: {len(all_texts)}")
    
    return all_texts, all_labels
