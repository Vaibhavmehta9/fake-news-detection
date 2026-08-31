import sys
import torch
from pathlib import Path

from .model import build_model
from .data_loader import prepare_sample_data, split_data, create_data_loaders
from .trainer import Trainer
from .config import DEVICE, NUM_EPOCHS, RANDOM_SEED

def main():
    """Main training pipeline."""
    
    print("="*80)
    print("FAKE NEWS DETECTION - BERT FINE-TUNING")
    print("="*80)
  
    torch.manual_seed(RANDOM_SEED)
   
    print("\n[1/5] Preparing data...")
    
    
    try:
        all_texts, all_labels = prepare_sample_data(
            'data/raw/True.csv',
            'data/raw/Fake.csv'
        )
    except FileNotFoundError:
        print("Error: Please download the dataset from:")
        print("https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("Extract true.csv and fake.csv to data/raw/ directory")
        sys.exit(1)
    

    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_data(
        all_texts, all_labels
    )
    
 
    print("\n[2/5] Creating data loaders...")
    
    dataloaders, tokenizer = create_data_loaders(
        train_texts, train_labels,
        val_texts, val_labels,
        test_texts, test_labels
    )
    
   
    print("\n[3/5] Building BERT model...")
    
    model = build_model(freeze_bert=False, device=DEVICE)
    

    print("\n[4/5] Initializing trainer and starting training...")
    
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        test_loader=dataloaders['test'],
        device=DEVICE
    )
    
   
    trainer.train(num_epochs=NUM_EPOCHS)
    
 
    print("\n[5/5] Evaluating on test set...")
    

    trainer.load_model()
    
 
    results = trainer.evaluate(dataloaders['test'], set_name="Test")
    

    trainer.plot_results()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Best Model saved to: {trainer.model_save_path}")
    print(f"Test Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"Test F1-Score: {results['metrics']['f1']:.4f}")

if __name__ == "__main__":
    main()
