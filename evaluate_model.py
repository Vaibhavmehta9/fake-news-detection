"""
Evaluate trained BERT fake news detection model (Test Set Only)
"""

import sys
import os
import torch
import pandas as pd
from pathlib import Path

from src.data_loader import prepare_sample_data, split_data, create_data_loaders
from src.model import build_model
from src.trainer import Trainer
from src.utils import calculate_metrics, print_classification_report, plot_confusion_matrix
from src.config import DEVICE, MODEL_SAVE_PATH, RANDOM_SEED

# Configuration (use config values)
MODEL_PATH = MODEL_SAVE_PATH

def main():
    """Evaluate the trained model on test set."""
    
    print("="*80)
    print("FAKE NEWS DETECTION - MODEL EVALUATION (TEST SET)")
    print("="*80)
    print(f"\nDevice: {DEVICE}")
    print(f"Model Path: {MODEL_PATH}")
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Error: Model not found at {MODEL_PATH}")
        print("Please ensure the .pth file is in the models directory")
        sys.exit(1)
    
    torch.manual_seed(RANDOM_SEED)
    
    print("\n[1/3] Preparing data...")
    try:
        all_texts, all_labels = prepare_sample_data(
            'data/raw/True.csv',
            'data/raw/Fake.csv'
        )
        print(f"✓ Loaded {len(all_texts)} samples")
    except FileNotFoundError as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)
    
    print("\n[2/3] Splitting data...")
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_data(
        all_texts, all_labels
    )
    print(f"✓ Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")
    
    print("\n[3/3] Creating data loaders...")
    dataloaders, tokenizer = create_data_loaders(
        train_texts, train_labels,
        val_texts, val_labels,
        test_texts, test_labels
    )
    print("✓ Data loaders created")
    
    print("\nBuilding model and loading weights...")
    model = build_model(freeze_bert=False, device=DEVICE)
    
    # Load pre-trained weights
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint)
        model = model.to(DEVICE)  # Ensure model is on the correct device
        model.eval()  # Set to evaluation mode
        print(f"✓ Model loaded successfully and moved to {DEVICE}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        test_loader=dataloaders['test'],
        device=DEVICE
    )
    
    # Evaluate only on test set
    print("\n" + "="*80)
    print("TEST SET EVALUATION")
    print("="*80)
    
    test_results = trainer.evaluate(dataloaders['test'], set_name="Test")
    
    # Display Results
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    
    metrics = test_results['metrics']
    print(f"\nAccuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    
    # Model Status
    print("\n" + "="*80)
    if metrics['accuracy'] >= 0.90 and metrics['f1'] >= 0.90:
        print("🎯 ✅ EXCELLENT MODEL - Ready for production!")
    elif metrics['accuracy'] >= 0.85 and metrics['f1'] >= 0.85:
        print("🎯 ✅ VERY GOOD MODEL - Good performance")
    elif metrics['accuracy'] >= 0.80 and metrics['f1'] >= 0.80:
        print("🎯 ✓ GOOD MODEL - Acceptable performance")
    else:
        print("⚠️ ⚡ MODEL NEEDS IMPROVEMENT - Consider retraining with optimized parameters")
    print("="*80)
    
    # Save evaluation report
    report_path = 'evaluation_report.txt'
    with open(report_path, 'w') as f:
        f.write("FAKE NEWS DETECTION - MODEL EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model Path: {MODEL_PATH}\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Evaluation Date: {pd.Timestamp.now()}\n\n")
        
        f.write("TEST SET METRICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall:    {metrics['recall']:.4f}\n")
        f.write(f"F1-Score:  {metrics['f1']:.4f}\n")
    
    print(f"\n✓ Detailed report saved to {report_path}")

if __name__ == "__main__":
    main()
