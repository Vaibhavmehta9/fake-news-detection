"""
Fake News Detection BERT Module
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .config import *
from .model import BERTFakeNewsDetector, build_model
from .predictor import FakeNewsPredictor
from .data_loader import FakeNewsDataset, create_data_loaders, prepare_sample_data, split_data
from .trainer import Trainer
from .utils import clean_text, calculate_metrics

__all__ = [
    'BERTFakeNewsDetector',
    'build_model',
    'FakeNewsPredictor',
    'FakeNewsDataset',
    'create_data_loaders',
    'prepare_sample_data',
    'split_data',
    'Trainer',
    'clean_text',
    'calculate_metrics',
]
