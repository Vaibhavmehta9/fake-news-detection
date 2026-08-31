# Training script for BERT fake news detector

import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
import os
from .utils import calculate_metrics, plot_training_history, plot_confusion_matrix, print_classification_report
from .config import DEVICE, LEARNING_RATE, WARMUP_STEPS, MAX_GRAD_NORM, WEIGHT_DECAY, NUM_EPOCHS, EARLY_STOPPING_PATIENCE, MODEL_SAVE_PATH

class Trainer:
    """Trainer class for BERT fake news detector."""
    
    def __init__(self, model, train_loader, val_loader, test_loader=None, device=DEVICE):
        """
        Initialize trainer.
        
        Args:
            model: BERT model instance
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader (optional)
            device: Device to use (CPU or CUDA)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        total_steps = len(train_loader) * NUM_EPOCHS
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=WARMUP_STEPS,
            num_training_steps=total_steps
        )
        
        # Tracking metrics
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with tqdm(self.train_loader, desc="Training") as pbar:
            for batch in pbar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
                self.scheduler.step()
                
                # Track metrics
                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                pbar.update(1)
                pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        metrics = calculate_metrics(all_labels, all_preds)
        
        return avg_loss, metrics['accuracy']
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            with tqdm(self.val_loader, desc="Validation") as pbar:
                for batch in pbar:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    # Forward pass
                    logits = self.model(input_ids, attention_mask)
                    loss = self.criterion(logits, labels)
                    
                    # Track metrics
                    total_loss += loss.item()
                    preds = torch.argmax(logits, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    
                    pbar.update(1)
        
        # Calculate validation metrics
        avg_loss = total_loss / len(self.val_loader)
        metrics = calculate_metrics(all_labels, all_preds)
        
        return avg_loss, metrics['accuracy'], all_labels, all_preds
    
    def train(self, num_epochs=NUM_EPOCHS):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        
        for epoch in range(num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'='*50}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            
            print(f"\nTraining Loss: {train_loss:.4f}")
            print(f"Training Accuracy: {train_acc:.4f}")
            
            # Validate
            val_loss, val_acc, val_labels, val_preds = self.validate()
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Validation Accuracy: {val_acc:.4f}")
            
            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_model()
                print("✓ Model saved (best validation loss)")
            else:
                self.patience_counter += 1
                print(f"Patience: {self.patience_counter}/{EARLY_STOPPING_PATIENCE}")
                
                if self.patience_counter >= EARLY_STOPPING_PATIENCE:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break
    
    def evaluate(self, data_loader, set_name="Test"):
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: Data loader for evaluation
            set_name: Name of the dataset (for printing)
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc=f"Evaluating {set_name}"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        metrics = calculate_metrics(all_labels, all_preds)
        
        print(f"\n{set_name} Set Results:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1']:.4f}")
        
        # Print detailed report
        print_classification_report(all_labels, all_preds)
        
        # Plot confusion matrix
        plot_confusion_matrix(all_labels, all_preds, 
                            save_path=f'{set_name.lower()}_confusion_matrix.png')
        
        return {
            'metrics': metrics,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
    
    def save_model(self, path=MODEL_SAVE_PATH):
        """Save model checkpoint."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path=MODEL_SAVE_PATH):
        """Load model checkpoint."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")
    
    def plot_results(self):
        """Plot training history."""
        plot_training_history(
            self.train_losses, self.val_losses,
            self.train_accuracies, self.val_accuracies,
            save_path='training_history.png'
        )
        print("Training history saved to training_history.png")
