# Configuration file for Fake News Detection project

import os
import torch

# ============ Device Configuration ============
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ============ Model Configuration ============
MODEL_NAME = 'bert-base-uncased'  # Full BERT for better accuracy
MAX_LENGTH = 256  # Increased for more context from articles
HIDDEN_SIZE = 256  # Larger for better representation
DROPOUT_RATE = 0.4  # Higher dropout to prevent overfitting
NUM_CLASSES = 2  # Binary classification: Real (0) or Fake (1)

# ============ Training Configuration ============
BATCH_SIZE = 32  # Optimized batch size for better convergence
LEARNING_RATE = 5e-5  # Optimal learning rate for fine-tuning
WARMUP_STEPS = 500  # Better warmup for stability
MAX_GRAD_NORM = 1.0
WEIGHT_DECAY = 0.01  # Regularization to prevent overfitting
NUM_EPOCHS = 8  # More epochs for better convergence
EARLY_STOPPING_PATIENCE = 5  # More patient to allow convergence

# ============ Data Configuration ============
TRAIN_SIZE = 0.8
VAL_SIZE = 0.1
TEST_SIZE = 0.1
RANDOM_SEED = 42

# ============ Paths ============
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

MODEL_SAVE_PATH = os.path.join(MODELS_DIR, 'bert_fake_news_model.pth')
TOKENIZER_SAVE_PATH = os.path.join(MODELS_DIR, 'tokenizer')

# ============ Preprocessing Configuration ============
REMOVE_SPECIAL_CHARS = True
REMOVE_STOPWORDS = False  # Can slow down training; BERT handles this
LOWERCASE = True

# ============ Evaluation Configuration ============
METRICS = ['accuracy', 'precision', 'recall', 'f1']
SAVE_BEST_MODEL = True
MONITOR_METRIC = 'val_loss'  # Options: 'val_loss', 'val_accuracy', 'val_f1'
