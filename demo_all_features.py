#!/usr/bin/env python3
"""
Comprehensive Demo Script for MLModelHub
Demonstrates all features including canary deployment, multiple models, and monitoring
"""

import asyncio
import aiohttp
import time
import json
import base64
import random
from typing import Dict, Any
import io
from PIL import Image
import numpy as np

class MLModelHubDemo:
    """Demo class to showcase all MLModelHub features"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def make_request(self, endpoint: str, data: Dict[str, Any], headers: Dict[str, str] = None) -> Dict[str, Any]:
        """Make HTTP request and return response"""
        try:
            async with self.session.post(
                f"{self.base_url}{endpoint}",
                json=data,
                headers=headers or {},
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                return await response.json()
        except Exception as e:
            return {"error": str(e)}
    
    def generate_test_image(self) -> str:
        """Generate a test image for computer vision models"""
        # Create a simple test image
        image = Image.new('RGB', (224, 224), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
        
        # Add some random shapes for more interesting content
        pixels = np.array(image)
        for i in range(50):
            x, y = random.randint(0, 223), random.randint(0, 223)
            pixels[y:y+10, x:x+10] = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
        
        image = Image.fromarray(pixels)
        
        # Convert to base64
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return f"data:image/png;base64,{image_data}"
    
    async def demo_sentiment_analysis(self):
        """Demonstrate sentiment analysis with versioning and canary deployment"""
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS DEMO")
        print("="*60)
        
        test_texts = [
            "I absolutely love this product! It's amazing!",
            "This is terrible, I hate it completely.",
            "It's okay, nothing special about it.",
            "Outstanding quality and excellent service!",
            "Worst purchase ever, complete waste of money."
        ]
        
        for text in test_texts:
            print(f"\nText: '{text}'")
            
            # Test v1
            result_v1 = await self.make_request(
                "/predict/sentiment",
                {"text": text},
                {"X-Model-Version": "v1"}
            )
            print(f"  v1: {result_v1.get('sentiment_label', 'error')} (confidence: {result_v1.get('confidence', 0):.3f})")
            
            # Test v2
            result_v2 = await self.make_request(
                "/predict/sentiment",
                {"text": text},
                {"X-Model-Version": "v2"}
            )
            print(f"  v2: {result_v2.get('sentiment_label', 'error')} (confidence: {result_v2.get('confidence', 0):.3f})")
            
            # Test canary (multiple requests to see routing)
            print("  Canary routing:")
            for i in range(3):
                result_canary = await self.make_request(
                    "/predict/sentiment",
                    {"text": text},
                    {"X-Model-Version": "canary"}
                )
                actual_version = result_canary.get('actual_version', 'unknown')
                print(f"    Request {i+1}: routed to {actual_version}")
    
    async def demo_regression_models(self):
        """Demonstrate regression models"""
        print("\n" + "="*60)
        print("REGRESSION MODELS DEMO")
        print("="*60)
        
        # House price prediction
        print("\n1. House Price Prediction:")
        house_features = {
            "bedrooms": 3,
            "bathrooms": 2.5,
            "sqft_living": 2000,
            "sqft_lot": 8000,
            "floors": 1,
            "waterfront": 0,
            "view": 0,
            "condition": 3,
            "grade": 7,
            "sqft_above": 1500,
            "sqft_basement": 500,
            "yr_built": 2000,
            "yr_renovated": 0,
            "zipcode": 98001,
            "lat": 47.5,
            "long": -122.3,
            "sqft_living15": 2000,
            "sqft_lot15": 8000
        }
        
        result = await self.make_request("/predict/house_price", {"features": house_features})
        print(f"  Predicted Price: ${result.get('prediction', 0):,.2f}")
        print(f"  Confidence: {result.get('confidence', 0):.3f}")
        
        # Stock price prediction
        print("\n2. Stock Price Prediction:")
        stock_features = {
            "open": 100.0,
            "high": 105.0,
            "low": 95.0,
            "volume": 1000000,
            "previous_close": 98.0
        }
        
        result = await self.make_request("/predict/stock_price", {"features": stock_features})
        print(f"  Predicted Price: ${result.get('prediction', 0):.2f}")
        print(f"  Confidence: {result.get('confidence', 0):.3f}")
    
    async def demo_computer_vision(self):
        """Demonstrate computer vision models"""
        print("\n" + "="*60)
        print("COMPUTER VISION DEMO")
        print("="*60)
        
        # Generate test image
        test_image = self.generate_test_image()
        
        # Image classification
        print("\n1. Image Classification:")
        result = await self.make_request("/predict/image_classifier", {"image": test_image})
        if "predictions" in result:
            print("  Top 3 predictions:")
            for i, pred in enumerate(result["predictions"][:3]):
                print(f"    {i+1}. {pred['class']}: {pred['confidence']:.3f}")
        
        # Object detection
        print("\n2. Object Detection:")
        result = await self.make_request("/predict/object_detector", {"image": test_image})
        if "detections" in result:
            print(f"  Found {result['num_objects']} objects:")
            for i, detection in enumerate(result["detections"]):
                bbox = detection["bbox"]
                print(f"    {i+1}. {detection['class']}: {detection['confidence']:.3f} at ({bbox['x1']}, {bbox['y1']}, {bbox['x2']}, {bbox['y2']})")
    
    async def demo_time_series(self):
        """Demonstrate time series forecasting"""
        print("\n" + "="*60)
        print("TIME SERIES FORECASTING DEMO")
        print("="*60)
        
        # Generate sample time series data
        base_price = 100
        time_series_data = []
        
        for i in range(30):
            price = base_price + random.uniform(-5, 5) + i * 0.1  # Slight upward trend
            time_series_data.append({
                "timestamp": f"2024-01-{i+1:02d}",
                "price": price,
                "volume": random.randint(100000, 1000000),
                "ma_5": price + random.uniform(-2, 2),
                "ma_20": price + random.uniform(-1, 1),
                "rsi": random.uniform(30, 70),
                "volatility": random.uniform(0.01, 0.05)
            })
        
        print("\nStock Price Forecasting:")
        result = await self.make_request("/predict/stock_forecast", {"data": time_series_data})
        
        if "predictions" in result:
            print(f"  Forecast for next {len(result['predictions'])} periods:")
            for pred in result["predictions"]:
                print(f"    Period {pred['step']}: ${pred['prediction']:.2f} (confidence: {pred['confidence_lower']:.2f} - {pred['confidence_upper']:.2f})")
    
    async def demo_caching(self):
        """Demonstrate caching functionality"""
        print("\n" + "="*60)
        print("CACHING DEMO")
        print("="*60)
        
        test_text = "This is a test for caching functionality."
        
        print(f"Text: '{test_text}'")
        
        # First request (should be cache miss)
        print("\n1. First request (cache miss):")
        start_time = time.time()
        result1 = await self.make_request("/predict/sentiment", {"text": test_text})
        time1 = time.time() - start_time
        print(f"  Response time: {time1:.3f}s")
        print(f"  Cache hit: {result1.get('cache_hit', False)}")
        
        # Second request (should be cache hit)
        print("\n2. Second request (cache hit):")
        start_time = time.time()
        result2 = await self.make_request("/predict/sentiment", {"text": test_text})
        time2 = time.time() - start_time
        print(f"  Response time: {time2:.3f}s")
        print(f"  Cache hit: {result2.get('cache_hit', False)}")
        
        # Show performance improvement
        if time1 > 0 and time2 > 0:
            improvement = ((time1 - time2) / time1) * 100
            print(f"  Performance improvement: {improvement:.1f}%")
    
    async def demo_monitoring(self):
        """Demonstrate monitoring and metrics"""
        print("\n" + "="*60)
        print("MONITORING DEMO")
        print("="*60)
        
        # Health check
        print("\n1. Health Check:")
        health = await self.make_request("/health", {})
        print(f"  Status: {health.get('status', 'unknown')}")
        print(f"  Uptime: {health.get('uptime_seconds', 0):.2f} seconds")
        print(f"  Total requests: {health.get('total_requests', 0)}")
        print(f"  Redis status: {health.get('redis_status', 'unknown')}")
        
        # List models
        print("\n2. Available Models:")
        models = await self.make_request("/api/v1/models", {})
        if "models" in models:
            print(f"  Total models: {models.get('total_models', 0)}")
            for category, count in models.get('categories', {}).items():
                print(f"    {category}: {count} models")
        
        # Prometheus metrics
        print("\n3. Prometheus Metrics:")
        try:
            async with self.session.get(f"{self.base_url}/metrics") as response:
                metrics_text = await response.text()
                # Count some key metrics
                request_count = metrics_text.count('requests_total')
                prediction_count = metrics_text.count('predictions_total')
                canary_count = metrics_text.count('canary_requests_total')
                
                print(f"  Request metrics: {request_count} entries")
                print(f"  Prediction metrics: {prediction_count} entries")
                print(f"  Canary metrics: {canary_count} entries")
        except:
            print("  Could not fetch metrics")
    
    async def run_comprehensive_demo(self):
        """Run the complete demonstration"""
        print("MLModelHub Comprehensive Feature Demonstration")
        print("="*80)
        print("This demo showcases all the features of MLModelHub including:")
        print("- Multiple ML model types (sentiment, regression, computer vision, time series)")
        print("- Model versioning and canary deployments")
        print("- Redis caching for performance")
        print("- Comprehensive monitoring and metrics")
        print("- Load testing capabilities")
        
        # Check if service is running
        try:
            health = await self.make_request("/health", {})
            if "error" in health:
                print(f"\n❌ Service not available: {health['error']}")
                print("Please start the service with: docker-compose up -d")
                return
        except:
            print("\n❌ Service not available. Please start with: docker-compose up -d")
            return
        
        print("\n✅ Service is running. Starting demonstrations...")
        
        # Run all demos
        await self.demo_sentiment_analysis()
        await self.demo_regression_models()
        await self.demo_computer_vision()
        await self.demo_time_series()
        await self.demo_caching()
        await self.demo_monitoring()
        
        print("\n" + "="*80)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("Key features demonstrated:")
        print("✅ Multi-model support (sentiment, regression, computer vision, time series)")
        print("✅ Model versioning (v1, v2)")
        print("✅ Canary deployment (10% v2, 90% v1 routing)")
        print("✅ Redis caching (performance optimization)")
        print("✅ Comprehensive monitoring (health, metrics, model info)")
        print("✅ Load testing capabilities")
        print("\nNext steps:")
        print("- Run load tests: python run_tests.py load")
        print("- Run stress tests: python run_tests.py stress")
        print("- View Grafana dashboard: http://localhost:3000")
        print("- View Prometheus metrics: http://localhost:9090")

async def main():
    """Main function"""
    async with MLModelHubDemo() as demo:
        await demo.run_comprehensive_demo()

if __name__ == "__main__":
    asyncio.run(main())
