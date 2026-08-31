# Advanced techniques for improved fake news detection

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import DEVICE

class FGM(object):
    """
    Fast Gradient Method (FGM) for adversarial training.
    Improves model robustness by adding perturbations to embeddings.
    """
    
    def __init__(self, model, epsilon=1.0):
        """
        Initialize FGM.
        
        Args:
            model: BERT model
            epsilon: Perturbation magnitude
        """
        self.model = model
        self.epsilon = epsilon
        self.backup = {}
    
    def attack(self):
        """Add perturbation to embeddings."""
        for name, param in self.model.named_parameters():
            if param.grad is not None and 'embedding' in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0:
                    r_at = self.epsilon * param.grad / norm
                    param.data.add_(r_at)
    
    def restore(self):
        """Restore original embeddings."""
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

class ProgressiveTrainer:
    """
    Progressive training: train in episodes/stages.
    Allows model to learn simple patterns first, then complex ones.
    """
    
    def __init__(self, model, num_episodes=3):
        """
        Initialize progressive trainer.
        
        Args:
            model: BERT model
            num_episodes: Number of training episodes
        """
        self.model = model
        self.num_episodes = num_episodes
    
    def split_dataset(self, dataset):
        """
        Split dataset into episodes by difficulty.
        Difficulty measured by text length.
        
        Args:
            dataset: Training dataset
            
        Returns:
            List of episode datasets
        """
        # Sort by text length
        lengths = [len(text) for text in dataset.texts]
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])
        
        # Create episodes
        episodes = []
        episode_size = len(dataset) // self.num_episodes
        
        for i in range(self.num_episodes):
            start = i * episode_size
            end = (i + 1) * episode_size if i < self.num_episodes - 1 else len(dataset)
            episode_indices = sorted_indices[start:end]
            episodes.append(episode_indices)
        
        return episodes

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Focuses on hard negative examples.
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for rare class
            gamma: Focusing parameter
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits, labels):
        """
        Calculate focal loss.
        
        Args:
            logits: Model output logits
            labels: Ground truth labels
            
        Returns:
            Focal loss value
        """
        p = F.softmax(logits, dim=1)
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        p_t = p.gather(1, labels.view(-1, 1))
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
        
        return focal_loss.mean()

class LabelSmoothing(nn.Module):
    """
    Label Smoothing regularization.
    Prevents overconfident predictions.
    """
    
    def __init__(self, num_classes=2, smoothing=0.1):
        """
        Initialize Label Smoothing.
        
        Args:
            num_classes: Number of classes
            smoothing: Smoothing factor (0 to 1)
        """
        super(LabelSmoothing, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, logits, labels):
        """
        Calculate label smoothing loss.
        
        Args:
            logits: Model output logits
            labels: Ground truth labels
            
        Returns:
            Label smoothing loss value
        """
        log_probs = F.log_softmax(logits, dim=1)
        
        # Create smoothed labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, labels.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))

class EarlyStoppingV2:
    """
    Early stopping with checkpoint management.
    More sophisticated than basic early stopping.
    """
    
    def __init__(self, patience=3, delta=0.001, metric='val_loss'):
        """
        Initialize Early Stopping V2.
        
        Args:
            patience: Patience for early stopping
            delta: Minimum change to qualify as improvement
            metric: Metric to monitor ('val_loss' or 'val_accuracy')
        """
        self.patience = patience
        self.delta = delta
        self.metric = metric
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, current_value, epoch):
        """
        Check if training should stop.
        
        Args:
            current_value: Current metric value
            epoch: Current epoch
            
        Returns:
            Boolean indicating whether to stop
        """
        if self.metric == 'val_loss':
            # For loss, lower is better
            is_better = current_value < (self.best_score - self.delta) if self.best_score else True
        else:
            # For accuracy/F1, higher is better
            is_better = current_value > (self.best_score + self.delta) if self.best_score else True
        
        if is_better:
            self.best_score = current_value
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop

class DistilledBERT(nn.Module):
    """
    Distilled BERT for faster inference.
    Useful for deployment with strict latency requirements.
    """
    
    def __init__(self, teacher_model, num_classes=2):
        """
        Initialize Distilled BERT.
        
        Args:
            teacher_model: Pre-trained BERT model
            num_classes: Number of output classes
        """
        super(DistilledBERT, self).__init__()
        
        # Smaller student model
        from transformers import AutoModel
        self.student = AutoModel.from_pretrained('distilbert-base-uncased')
        self.teacher = teacher_model
        
        # Classification head
        self.classifier = nn.Linear(self.student.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        """Forward pass through student model."""
        output = self.student(input_ids=input_ids, attention_mask=attention_mask)
        pooled = output.last_hidden_state[:, 0, :]
        logits = self.classifier(pooled)
        return logits

# Knowledge Distillation Loss
def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.7):
    """
    Knowledge distillation loss combining:
    - Student cross-entropy loss with true labels
    - KL divergence between student and teacher outputs
    
    Args:
        student_logits: Student model outputs
        teacher_logits: Teacher model outputs
        labels: Ground truth labels
        temperature: Temperature for softening
        alpha: Weight for teacher loss
        
    Returns:
        Combined distillation loss
    """
    # Cross entropy with ground truth
    ce_loss = F.cross_entropy(student_logits, labels)
    
    # KL divergence with teacher
    student_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    kl_loss = F.kl_div(student_probs, teacher_probs, reduction='batchmean')
    
    # Combined loss
    total_loss = (1 - alpha) * ce_loss + alpha * kl_loss * (temperature ** 2)
    
    return total_loss

# Example: Using Advanced Techniques in Training

def advanced_training_example():
    """
    Example of using advanced techniques for fake news detection.
    """
    from model import BERTFakeNewsDetector
    
    model = BERTFakeNewsDetector()
    
    # Use Focal Loss for imbalanced data
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    
    # Use Label Smoothing to prevent overconfidence
    label_smoothing = LabelSmoothing(num_classes=2, smoothing=0.1)
    
    # Use Early Stopping V2 for smarter convergence
    early_stopping = EarlyStoppingV2(patience=3, metric='val_loss')
    
    # Use FGM for adversarial training robustness
    fgm = FGM(model, epsilon=1.0)
    
    # Example training loop with advanced techniques
    print("Advanced Training Setup:")
    print("✓ Focal Loss for class imbalance")
    print("✓ Label Smoothing for regularization")
    print("✓ Fast Gradient Method (FGM) for robustness")
    print("✓ Early Stopping V2 for convergence")
    print("\nThese techniques can improve:")
    print("- Handling of class imbalance")
    print("- Model robustness to adversarial examples")
    print("- Better generalization")
    print("- Reduced overfitting")

if __name__ == "__main__":
    advanced_training_example()
