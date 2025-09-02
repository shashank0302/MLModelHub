"""
Version-aware sentiment analysis model
Supports loading different model versions (v1, v2) based on header
"""

import pickle
import os
import logging
from typing import Dict, Any, Optional
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

class VersionedSentimentAnalyzer:
    def __init__(self):
        self.models = {}  # Cache for loaded models
        self._load_all_models()
    
    def _load_all_models(self):
        """Load all available model versions"""
        model_versions = ["v1", "v2"]
        
        for version in model_versions:
            model_path = f"models/sentiment_{version}.pkl"
            try:
                if os.path.exists(model_path) and os.path.getsize(model_path) > 1000:
                    with open(model_path, 'rb') as f:
                        self.models[version] = pickle.load(f)
                    logger.info(f"Loaded sentiment model {version} from {model_path}")
                else:
                    logger.warning(f"Model file {model_path} not found or too small")
            except Exception as e:
                logger.error(f"Error loading model {version}: {e}")
    
    def predict_sentiment(self, text: str, version: str = "v1") -> Dict[str, Any]:
        """
        Predict sentiment using specified model version
        
        Args:
            text (str): Input text for sentiment analysis
            version (str): Model version to use ("v1" or "v2")
            
        Returns:
            Dict containing sentiment score and label
        """
        try:
            # Validate version
            if version not in self.models:
                available_versions = list(self.models.keys())
                raise ValueError(f"Model version '{version}' not available. Available versions: {available_versions}")
            
            model = self.models[version]
            
            # Get prediction from the trained model
            prediction = model.predict([text])[0]
            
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
                "model_version": version,
                "prediction_method": f"trained_ml_model_{version}",
                "textblob_score": round(textblob_score, 3)
            }
            
        except Exception as e:
            logger.error(f"Prediction failed with model {version}: {str(e)}")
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
                    "model_version": version,
                    "prediction_method": f"fallback_textblob_{version}",
                    "error": f"ML model {version} failed, using TextBlob fallback: {str(e)}"
                }
            except Exception as fallback_error:
                return {
                    "error": f"All prediction methods failed for {version}: {str(e)}, fallback error: {str(fallback_error)}",
                    "text": text,
                    "model_version": version
                }
    
    def get_available_versions(self) -> list:
        """Get list of available model versions"""
        return list(self.models.keys())

# Global instance for easy access
versioned_sentiment_analyzer = VersionedSentimentAnalyzer()

def predict_sentiment_versioned(text: str, version: str = "v1") -> Dict[str, Any]:
    """Global function to predict sentiment with version support"""
    return versioned_sentiment_analyzer.predict_sentiment(text, version)
