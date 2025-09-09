"""
Time Series forecasting models for various prediction tasks
Supports stock price forecasting, sales forecasting, weather prediction, etc.
"""

import pickle
import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import json
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class TimeSeriesHub:
    def __init__(self):
        self.models = {}  # Cache for loaded models
        self.scalers = {}  # Cache for feature scalers
        self._load_all_models()
    
    def _load_all_models(self):
        """Load all available time series models"""
        model_configs = {
            "stock_forecast": {
                "features": ["price", "volume", "ma_5", "ma_20", "rsi", "volatility"],
                "target": "next_price",
                "lookback_window": 20,
                "forecast_horizon": 5
            },
            "sales_forecast": {
                "features": ["sales", "trend", "seasonality", "marketing_spend", "holiday_indicator"],
                "target": "next_sales",
                "lookback_window": 30,
                "forecast_horizon": 7
            },
            "weather_forecast": {
                "features": ["temperature", "humidity", "pressure", "wind_speed", "precipitation"],
                "target": "next_temperature",
                "lookback_window": 24,
                "forecast_horizon": 12
            }
        }
        
        for model_name, config in model_configs.items():
            try:
                # Create dummy models for demonstration
                self._create_dummy_model(model_name, config)
                logger.info(f"Created dummy time series model for {model_name}")
            except Exception as e:
                logger.error(f"Error creating time series model {model_name}: {e}")
    
    def _create_dummy_model(self, model_name: str, config: Dict[str, Any]):
        """Create a dummy model for demonstration purposes"""
        try:
            # Generate synthetic time series data
            n_samples = 1000
            lookback = config["lookback_window"]
            n_features = len(config["features"])
            
            # Create time series data with trends and seasonality
            time_index = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
            
            # Generate base time series
            if model_name == "stock_forecast":
                # Stock price with random walk and trend
                base_price = 100
                returns = np.random.normal(0.001, 0.02, n_samples)  # Daily returns
                price_series = [base_price]
                for ret in returns[1:]:
                    price_series.append(price_series[-1] * (1 + ret))
                
                # Create features
                data = []
                for i in range(lookback, n_samples):
                    window_prices = price_series[i-lookback:i]
                    features = [
                        window_prices[-1],  # current price
                        np.random.uniform(100000, 1000000),  # volume
                        np.mean(window_prices[-5:]),  # ma_5
                        np.mean(window_prices[-20:]),  # ma_20
                        np.random.uniform(30, 70),  # rsi
                        np.std(window_prices)  # volatility
                    ]
                    target = price_series[i]  # next price
                    data.append(features + [target])
            
            elif model_name == "sales_forecast":
                # Sales with seasonality and trend
                trend = np.linspace(1000, 2000, n_samples)
                seasonality = 500 * np.sin(2 * np.pi * np.arange(n_samples) / 365)  # Annual seasonality
                noise = np.random.normal(0, 100, n_samples)
                sales_series = trend + seasonality + noise
                
                # Create features
                data = []
                for i in range(lookback, n_samples):
                    window_sales = sales_series[i-lookback:i]
                    features = [
                        window_sales[-1],  # current sales
                        np.polyfit(range(lookback), window_sales, 1)[0],  # trend
                        np.sin(2 * np.pi * i / 365),  # seasonality
                        np.random.uniform(1000, 5000),  # marketing spend
                        int(i % 30 < 3)  # holiday indicator (every 30 days)
                    ]
                    target = sales_series[i]  # next sales
                    data.append(features + [target])
            
            else:  # weather_forecast
                # Temperature with daily cycle and seasonal variation
                daily_cycle = 10 * np.sin(2 * np.pi * np.arange(n_samples) / 24)  # Daily cycle
                seasonal_cycle = 15 * np.sin(2 * np.pi * np.arange(n_samples) / 365)  # Seasonal
                noise = np.random.normal(0, 2, n_samples)
                temp_series = 20 + daily_cycle + seasonal_cycle + noise
                
                # Create features
                data = []
                for i in range(lookback, n_samples):
                    window_temp = temp_series[i-lookback:i]
                    features = [
                        window_temp[-1],  # current temperature
                        np.random.uniform(30, 80),  # humidity
                        np.random.uniform(1000, 1020),  # pressure
                        np.random.uniform(0, 20),  # wind speed
                        np.random.uniform(0, 10)  # precipitation
                    ]
                    target = temp_series[i]  # next temperature
                    data.append(features + [target])
            
            # Convert to numpy arrays
            data_array = np.array(data)
            X = data_array[:, :-1]  # Features
            y = data_array[:, -1]   # Target
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_scaled, y)
            
            # Save model and scaler
            os.makedirs("models", exist_ok=True)
            with open(f"models/{model_name}_timeseries.pkl", 'wb') as f:
                pickle.dump(model, f)
            with open(f"models/{model_name}_scaler.pkl", 'wb') as f:
                pickle.dump(scaler, f)
            
            self.models[model_name] = {
                "model": model,
                "config": config
            }
            self.scalers[model_name] = scaler
            
        except Exception as e:
            logger.error(f"Error creating dummy model for {model_name}: {e}")
    
    def predict(self, model_name: str, time_series_data: List[Dict[str, Any]], forecast_steps: int = 1) -> Dict[str, Any]:
        """
        Make time series prediction
        
        Args:
            model_name: Name of the model to use
            time_series_data: List of time series data points
            forecast_steps: Number of steps to forecast ahead
            
        Returns:
            Dict containing prediction results
        """
        try:
            if model_name not in self.models:
                available_models = list(self.models.keys())
                raise ValueError(f"Model '{model_name}' not available. Available models: {available_models}")
            
            model_info = self.models[model_name]
            model = model_info["model"]
            config = model_info["config"]
            scaler = self.scalers[model_name]
            
            # Prepare features from time series data
            if len(time_series_data) < config["lookback_window"]:
                raise ValueError(f"Insufficient data. Need at least {config['lookback_window']} data points, got {len(time_series_data)}")
            
            # Extract features from the most recent window
            recent_data = time_series_data[-config["lookback_window"]:]
            
            # Convert to feature vector based on model type
            if model_name == "stock_forecast":
                prices = [point.get("price", 0) for point in recent_data]
                features = [
                    prices[-1],  # current price
                    recent_data[-1].get("volume", 1000000),  # volume
                    np.mean(prices[-5:]),  # ma_5
                    np.mean(prices[-20:]),  # ma_20
                    recent_data[-1].get("rsi", 50),  # rsi
                    np.std(prices)  # volatility
                ]
            elif model_name == "sales_forecast":
                sales = [point.get("sales", 0) for point in recent_data]
                features = [
                    sales[-1],  # current sales
                    np.polyfit(range(len(sales)), sales, 1)[0],  # trend
                    np.sin(2 * np.pi * len(time_series_data) / 365),  # seasonality
                    recent_data[-1].get("marketing_spend", 2000),  # marketing spend
                    recent_data[-1].get("holiday_indicator", 0)  # holiday indicator
                ]
            else:  # weather_forecast
                temperatures = [point.get("temperature", 20) for point in recent_data]
                features = [
                    temperatures[-1],  # current temperature
                    recent_data[-1].get("humidity", 50),  # humidity
                    recent_data[-1].get("pressure", 1013),  # pressure
                    recent_data[-1].get("wind_speed", 5),  # wind speed
                    recent_data[-1].get("precipitation", 0)  # precipitation
                ]
            
            # Scale features
            X = np.array(features).reshape(1, -1)
            X_scaled = scaler.transform(X)
            
            # Make prediction
            prediction = model.predict(X_scaled)[0]
            
            # Generate confidence interval (simplified)
            confidence_interval = prediction * 0.1  # 10% margin
            
            # Generate forecast for multiple steps if requested
            forecasts = []
            current_features = features.copy()
            
            for step in range(forecast_steps):
                # Make prediction for this step
                X_step = np.array(current_features).reshape(1, -1)
                X_step_scaled = scaler.transform(X_step)
                step_prediction = model.predict(X_step_scaled)[0]
                
                forecasts.append({
                    "step": step + 1,
                    "prediction": round(float(step_prediction), 2),
                    "confidence_lower": round(float(step_prediction - confidence_interval), 2),
                    "confidence_upper": round(float(step_prediction + confidence_interval), 2)
                })
                
                # Update features for next step (simplified)
                if model_name == "stock_forecast":
                    current_features[0] = step_prediction  # Update price
                elif model_name == "sales_forecast":
                    current_features[0] = step_prediction  # Update sales
                else:  # weather_forecast
                    current_features[0] = step_prediction  # Update temperature
            
            return {
                "model_name": model_name,
                "forecast_steps": forecast_steps,
                "predictions": forecasts,
                "next_prediction": round(float(prediction), 2),
                "confidence_interval": round(float(confidence_interval), 2),
                "lookback_window": config["lookback_window"],
                "data_points_used": len(recent_data),
                "model_type": "time_series"
            }
            
        except Exception as e:
            logger.error(f"Prediction failed for model {model_name}: {str(e)}")
            return {
                "error": f"Prediction failed for {model_name}: {str(e)}",
                "model_name": model_name,
                "model_type": "time_series"
            }
    
    def get_available_models(self) -> List[str]:
        """Get list of available time series models"""
        return list(self.models.keys())

# Global instance for easy access
timeseries_hub = TimeSeriesHub()

def predict_time_series(model_name: str, time_series_data: List[Dict[str, Any]], forecast_steps: int = 1) -> Dict[str, Any]:
    """Global function to make time series predictions"""
    return timeseries_hub.predict(model_name, time_series_data, forecast_steps)
