# BERT-based model for fake news detection

import torch
import torch.nn as nn
from transformers import AutoModel
from .config import MODEL_NAME, HIDDEN_SIZE, DROPOUT_RATE, NUM_CLASSES, DEVICE

class BERTFakeNewsDetector(nn.Module):
    """
    BERT-based model for fake news classification.
    
    Architecture:
    - Pre-trained BERT model (frozen or partially unfrozen)
    - Dropout layer for regularization
    - Dense layer with ReLU activation
    - Output layer with softmax for binary classification
    """
    
    def __init__(self, model_name=MODEL_NAME, hidden_size=HIDDEN_SIZE, 
                 dropout_rate=DROPOUT_RATE, num_classes=NUM_CLASSES):
        """
        Initialize the model.
        
        Args:
            model_name: Name of pre-trained BERT/DistilBERT model
            hidden_size: Size of hidden layer
            dropout_rate: Dropout probability
            num_classes: Number of output classes (2 for binary classification)
        """
        super(BERTFakeNewsDetector, self).__init__()
        
        # Load pre-trained BERT or DistilBERT
        self.bert = AutoModel.from_pretrained(model_name)
        self.bert_hidden_size = self.bert.config.hidden_size
        
        # Classification head
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dense = nn.Linear(self.bert_hidden_size, hidden_size)
        self.activation = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        """
        Forward pass through the model.
        
        Args:
            input_ids: Tokenized input IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            
        Returns:
            logits: Output logits [batch_size, num_classes]
        """
        # Get BERT/DistilBERT output
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token representation (first token)
        # For DistilBERT, it's last_hidden_state[:, 0, :]
        # For BERT, it's pooler_output or last_hidden_state[:, 0, :]
        if hasattr(bert_output, 'pooler_output') and bert_output.pooler_output is not None:
            # BERT has pooler
            pooled_output = bert_output.pooler_output
        else:
            # DistilBERT doesn't have pooler, use [CLS] token
            pooled_output = bert_output.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        
        # Classification head
        x = self.dropout1(pooled_output)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout2(x)
        logits = self.classifier(x)
        
        return logits
    
    def freeze_bert_layers(self, freeze=True):
        """
        Freeze or unfreeze BERT/DistilBERT layers.
        
        Args:
            freeze: Boolean to freeze (True) or unfreeze (False)
        """
        for param in self.bert.parameters():
            param.requires_grad = not freeze
        
        if freeze:
            print("BERT/DistilBERT layers frozen - only classification head will be trained")
        else:
            print("BERT/DistilBERT layers unfrozen - full fine-tuning enabled")
    
    def freeze_partial_bert(self, num_frozen_layers=3):
        """
        Freeze first N layers of BERT/DistilBERT (advanced fine-tuning).
        
        Args:
            num_frozen_layers: Number of layers to freeze (0-5 for DistilBERT, 0-11 for BERT-base)
        """
        # Handle different architectures
        if hasattr(self.bert, 'encoder') and hasattr(self.bert.encoder, 'layer'):
            # BERT architecture
            for i, layer in enumerate(self.bert.encoder.layer):
                if i < num_frozen_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                else:
                    for param in layer.parameters():
                        param.requires_grad = True
        elif hasattr(self.bert, 'transformer') and hasattr(self.bert.transformer, 'layer'):
            # DistilBERT architecture
            for i, layer in enumerate(self.bert.transformer.layer):
                if i < num_frozen_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                else:
                    for param in layer.parameters():
                        param.requires_grad = True
        
        print(f"First {num_frozen_layers} layers frozen")
    
    def get_trainable_parameters_count(self):
        """
        Get count of trainable parameters.
        
        Returns:
            Number of trainable parameters
        """
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable ratio: {100 * trainable_params / total_params:.2f}%")
        
        return trainable_params

def build_model(freeze_bert=True, device=DEVICE):
    """
    Build and configure BERT fake news detector.
    
    Args:
        freeze_bert: Whether to freeze BERT layers
        device: Device to use (CPU or CUDA)
        
    Returns:
        Model instance on the specified device
    """
    model = BERTFakeNewsDetector()
    
    if freeze_bert:
        model.freeze_bert_layers(freeze=True)
    
    model = model.to(device)
    model.get_trainable_parameters_count()
    
    return model
