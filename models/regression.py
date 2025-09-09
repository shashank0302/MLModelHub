"""
Regression models for various prediction tasks
Supports house price prediction, stock price prediction, etc.
"""

import pickle
import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import json

logger = logging.getLogger(__name__)

class RegressionModelHub:
    def __init__(self):
        self.models = {}  # Cache for loaded models
        self.scalers = {}  # Cache for feature scalers
        self._load_all_models()
    
    def _load_all_models(self):
        """Load all available regression models"""
        model_configs = {
            "house_price": {
                "features": ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront", "view", "condition", "grade", "sqft_above", "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat", "long", "sqft_living15", "sqft_lot15"],
                "target": "price",
                "model_type": "random_forest"
            },
            "stock_price": {
                "features": ["open", "high", "low", "volume", "previous_close"],
                "target": "close",
                "model_type": "gradient_boosting"
            },
            "sales_forecast": {
                "features": ["month", "quarter", "year", "previous_sales", "marketing_spend", "seasonality"],
                "target": "sales",
                "model_type": "linear_regression"
            }
        }
        
        for model_name, config in model_configs.items():
            model_path = f"models/{model_name}_regression.pkl"
            scaler_path = f"models/{model_name}_scaler.pkl"
            
            try:
                if os.path.exists(model_path) and os.path.getsize(model_path) > 1000:
                    with open(model_path, 'rb') as f:
                        self.models[model_name] = pickle.load(f)
                    
                    # Load scaler if exists
                    if os.path.exists(scaler_path):
                        with open(scaler_path, 'rb') as f:
                            self.scalers[model_name] = pickle.load(f)
                    
                    logger.info(f"Loaded regression model {model_name} from {model_path}")
                else:
                    # Create a dummy model for demonstration
                    self._create_dummy_model(model_name, config)
                    logger.info(f"Created dummy regression model for {model_name}")
            except Exception as e:
                logger.error(f"Error loading regression model {model_name}: {e}")
                self._create_dummy_model(model_name, config)
    
    def _create_dummy_model(self, model_name: str, config: Dict[str, Any]):
        """Create a dummy model for demonstration purposes"""
        try:
            # Generate synthetic training data
            n_samples = 1000
            n_features = len(config["features"])
            
            # Create random features
            X = np.random.randn(n_samples, n_features)
            
            # Create target with some relationship to features
            if model_name == "house_price":
                # House price: bedrooms * 50k + bathrooms * 30k + sqft_living * 200 + noise
                y = (X[:, 0] * 50000 + X[:, 1] * 30000 + X[:, 2] * 200 + 
                     np.random.normal(0, 50000, n_samples))
            elif model_name == "stock_price":
                # Stock price: weighted average of OHLC + volume influence
                y = (X[:, 0] * 0.3 + X[:, 1] * 0.3 + X[:, 2] * 0.3 + 
                     X[:, 3] * 0.01 + np.random.normal(0, 5, n_samples))
            else:  # sales_forecast
                # Sales: seasonal pattern + marketing spend + noise
                y = (np.sin(X[:, 0] * 2 * np.pi / 12) * 1000 +  # Monthly seasonality
                     X[:, 4] * 0.1 +  # Marketing spend
                     np.random.normal(0, 100, n_samples))
            
            # Train model
            if config["model_type"] == "random_forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif config["model_type"] == "gradient_boosting":
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            else:  # linear_regression
                model = LinearRegression()
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Train model
            model.fit(X_scaled, y)
            
            # Save model and scaler
            os.makedirs("models", exist_ok=True)
            with open(f"models/{model_name}_regression.pkl", 'wb') as f:
                pickle.dump(model, f)
            with open(f"models/{model_name}_scaler.pkl", 'wb') as f:
                pickle.dump(scaler, f)
            
            self.models[model_name] = model
            self.scalers[model_name] = scaler
            
        except Exception as e:
            logger.error(f"Error creating dummy model for {model_name}: {e}")
    
    def predict(self, model_name: str, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Make prediction using specified regression model
        
        Args:
            model_name: Name of the model to use
            features: Dictionary of feature values
            
        Returns:
            Dict containing prediction and metadata
        """
        try:
            if model_name not in self.models:
                available_models = list(self.models.keys())
                raise ValueError(f"Model '{model_name}' not available. Available models: {available_models}")
            
            model = self.models[model_name]
            scaler = self.scalers.get(model_name)
            
            # Get model configuration
            model_configs = {
                "house_price": {
                    "features": ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront", "view", "condition", "grade", "sqft_above", "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat", "long", "sqft_living15", "sqft_lot15"],
                    "target": "price"
                },
                "stock_price": {
                    "features": ["open", "high", "low", "volume", "previous_close"],
                    "target": "close"
                },
                "sales_forecast": {
                    "features": ["month", "quarter", "year", "previous_sales", "marketing_spend", "seasonality"],
                    "target": "sales"
                }
            }
            
            config = model_configs[model_name]
            expected_features = config["features"]
            
            # Validate and prepare features
            feature_vector = []
            missing_features = []
            
            for feature in expected_features:
                if feature in features:
                    feature_vector.append(features[feature])
                else:
                    # Use default values for missing features
                    if model_name == "house_price":
                        defaults = {"bedrooms": 3, "bathrooms": 2, "sqft_living": 2000, "sqft_lot": 8000, "floors": 1, "waterfront": 0, "view": 0, "condition": 3, "grade": 7, "sqft_above": 1500, "sqft_basement": 500, "yr_built": 2000, "yr_renovated": 0, "zipcode": 98001, "lat": 47.5, "long": -122.3, "sqft_living15": 2000, "sqft_lot15": 8000}
                    elif model_name == "stock_price":
                        defaults = {"open": 100, "high": 105, "low": 95, "volume": 1000000, "previous_close": 100}
                    else:  # sales_forecast
                        defaults = {"month": 6, "quarter": 2, "year": 2024, "previous_sales": 10000, "marketing_spend": 5000, "seasonality": 1.0}
                    
                    feature_vector.append(defaults.get(feature, 0))
                    missing_features.append(feature)
            
            # Convert to numpy array and scale
            X = np.array(feature_vector).reshape(1, -1)
            if scaler:
                X = scaler.transform(X)
            
            # Make prediction
            prediction = model.predict(X)[0]
            
            # Calculate confidence based on feature completeness
            confidence = max(0.1, 1.0 - (len(missing_features) / len(expected_features)) * 0.5)
            
            return {
                "model_name": model_name,
                "prediction": round(float(prediction), 2),
                "confidence": round(confidence, 3),
                "features_used": len(expected_features) - len(missing_features),
                "features_total": len(expected_features),
                "missing_features": missing_features,
                "feature_values": features,
                "model_type": "regression"
            }
            
        except Exception as e:
            logger.error(f"Prediction failed for model {model_name}: {str(e)}")
            return {
                "error": f"Prediction failed for {model_name}: {str(e)}",
                "model_name": model_name,
                "model_type": "regression"
            }
    
    def get_available_models(self) -> List[str]:
        """Get list of available regression models"""
        return list(self.models.keys())

# Global instance for easy access
regression_hub = RegressionModelHub()

def predict_regression(model_name: str, features: Dict[str, float]) -> Dict[str, Any]:
    """Global function to make regression predictions"""
    return regression_hub.predict(model_name, features)
