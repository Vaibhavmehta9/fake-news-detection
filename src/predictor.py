# Inference and prediction module

import torch
import os
from transformers import AutoTokenizer
from .model import BERTFakeNewsDetector
from .utils import clean_text
from .config import MODEL_SAVE_PATH, DEVICE, MODEL_NAME, MAX_LENGTH

class FakeNewsPredictor:
    """Inference class for fake news detection."""
    
    def __init__(self, model_path=MODEL_SAVE_PATH, device=DEVICE):
        """
        Initialize predictor with trained model.
        
        Args:
            model_path: Path to saved model
            device: Device to use
            
        Raises:
            FileNotFoundError: If model file not found
            RuntimeError: If model loading fails
        """
        self.device = device
        
        # Validate model file exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer: {str(e)}")
        
        try:
            # Load model architecture
            self.model = BERTFakeNewsDetector()
            
            # Load pre-trained weights
            checkpoint = torch.load(model_path, map_location=device)
            self.model.load_state_dict(checkpoint)
            
            # Move to device
            self.model.to(device)
            self.model.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load model weights: {str(e)}")
        
        self.class_names = ['Real News', 'Fake News']
    
    def predict(self, text):
        """
        Predict if text is real or fake news.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction and confidence
            
        Raises:
            ValueError: If text is empty or invalid
        """
        if not text or len(text.strip()) < 10:
            raise ValueError("Text must be at least 10 characters long")
        
        try:
            # Clean and tokenize
            cleaned_text = clean_text(text)
            
            encoding = self.tokenizer(
                cleaned_text,
                max_length=MAX_LENGTH,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Forward pass
            with torch.no_grad():
                logits = self.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=1)
                pred_label = torch.argmax(logits, dim=1)
            
            confidence = probs[0][pred_label].item()
            prediction = self.class_names[pred_label.item()]
            
            return {
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': {
                    'real': probs[0][0].item(),
                    'fake': probs[0][1].item()
                }
            }
        except RuntimeError as e:
            if "CUDA" in str(e):
                raise RuntimeError(f"GPU error during inference: {str(e)}. Try restarting the app.")
            else:
                raise RuntimeError(f"Model inference error: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during prediction: {type(e).__name__}: {str(e)}")
    
    def predict_batch(self, texts):
        """
        Predict on multiple texts.
        
        Args:
            texts: List of texts
            
        Returns:
            List of predictions
        """
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results

# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = FakeNewsPredictor()
    
    # Test samples
    test_samples = [
        "COVID-19 vaccine contains microchips that track people's location. "
        "This is a government conspiracy to control the population.",
        
        "According to recent scientific studies, regular exercise improves "
        "cardiovascular health and reduces the risk of heart disease.",
        
        "Breaking: Local community raises funds for new school playground. "
        "The initiative has received support from residents and local businesses."
    ]
    
    # Make predictions
    print("\n" + "="*80)
    print("FAKE NEWS DETECTION PREDICTIONS")
    print("="*80)
    
    for i, text in enumerate(test_samples, 1):
        result = predictor.predict(text)
        print(f"\nSample {i}:")
        print(f"Text: {text[:100]}...")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Real News: {result['probabilities']['real']:.2%}")
        print(f"Fake News: {result['probabilities']['fake']:.2%}")
        print("-" * 80)
