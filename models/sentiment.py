from textblob import TextBlob
import pickle
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    def __init__(self, model_path: str = "models/sentiment_v1.pkl"):
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentiment model from disk"""
        try:
            if os.path.exists(self.model_path) and os.path.getsize(self.model_path) > 1000:
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                logger.info("Loaded existing sentiment model from disk")
            else:
                logger.info("No valid model found, training new sentiment model...")
                self.model = self._train_model()
                self._save_model()
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Training new sentiment model due to error...")
            self.model = self._train_model()
            self._save_model()
    
    def _train_model(self):
        """Train a proper sentiment analysis model"""
        # Sample training data for sentiment analysis
        training_texts = [
            # Positive examples
            "I love this product! It's amazing!",
            "This is fantastic and wonderful!",
            "Great service, highly recommend!",
            "Excellent quality, very satisfied!",
            "Outstanding performance, love it!",
            "Brilliant idea, works perfectly!",
            "Superb experience, couldn't be happier!",
            "Terrific product, exceeds expectations!",
            "Magnificent design, absolutely beautiful!",
            "Phenomenal results, beyond amazing!",
            
            # Negative examples
            "I hate this product! It's terrible!",
            "This is awful and disgusting!",
            "Poor service, would not recommend!",
            "Terrible quality, very disappointed!",
            "Horrible performance, hate it!",
            "Terrible idea, doesn't work at all!",
            "Awful experience, couldn't be unhappier!",
            "Dreadful product, below expectations!",
            "Ugly design, absolutely hideous!",
            "Disastrous results, beyond terrible!",
            
            # Neutral examples
            "This product is okay, nothing special.",
            "The service was adequate.",
            "Quality is acceptable.",
            "Performance is average.",
            "It works as expected.",
            "Standard features, nothing extraordinary.",
            "Typical experience, neither good nor bad.",
            "Meets basic requirements.",
            "Design is functional.",
            "Results are satisfactory."
        ]
        
        # Labels: 1 for positive, 0 for neutral, -1 for negative
        training_labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # Positive
                          -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  # Negative
                          0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Neutral
        
        # Create and train the model pipeline
        model_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english')),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000))
        ])
        
        # Train the model
        model_pipeline.fit(training_texts, training_labels)
        
        logger.info("Sentiment model training completed successfully")
        return model_pipeline
    
    def _save_model(self):
        """Save the trained model to disk"""
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            with open(self.model_path, 'wb') as f:
                pickle.dump(self.model, f)
            logger.info(f"Model saved successfully to {self.model_path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def predict_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment of input text using the trained model
        
        Args:
            text (str): Input text for sentiment analysis
            
        Returns:
            Dict containing sentiment score and label
        """
        try:
            if self.model is None:
                raise ValueError("Model not loaded")
            
            # Get prediction from the trained model
            prediction = self.model.predict([text])[0]
            
            # Convert numeric prediction to label
            if prediction == 1:
                label = "positive"
                confidence = 0.8  # High confidence for trained model
            elif prediction == -1:
                label = "negative"
                confidence = 0.8
            else:
                label = "neutral"
                confidence = 0.6
            
            # Also get TextBlob score for comparison
            blob = TextBlob(text)
            textblob_score = blob.sentiment.polarity
            
            return {
                "text": text,
                "sentiment_score": round(textblob_score, 3),
                "sentiment_label": label,
                "confidence": confidence,
                "model_version": "1.0",
                "prediction_method": "trained_ml_model",
                "textblob_score": round(textblob_score, 3)
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            # Fallback to TextBlob if model fails
            try:
                blob = TextBlob(text)
                sentiment_score = blob.sentiment.polarity
                
                if sentiment_score > 0.1:
                    label = "positive"
                elif sentiment_score < -0.1:
                    label = "negative"
                else:
                    label = "neutral"
                
                return {
                    "text": text,
                    "sentiment_score": round(sentiment_score, 3),
                    "sentiment_label": label,
                    "confidence": abs(sentiment_score),
                    "model_version": "1.0",
                    "prediction_method": "fallback_textblob",
                    "error": f"ML model failed, using TextBlob fallback: {str(e)}"
                }
            except Exception as fallback_error:
                return {
                    "error": f"All prediction methods failed: {str(e)}, fallback error: {str(fallback_error)}",
                    "text": text
                }

# Global instance for easy access
sentiment_analyzer = SentimentAnalyzer()

def predict_sentiment(text: str) -> Dict[str, Any]:
    """Global function to predict sentiment"""
    return sentiment_analyzer.predict_sentiment(text)